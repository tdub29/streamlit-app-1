"""Compare a TrackMan file with the data the pitch classifier and Stuff+ were trained on, and with
the candidate models switched on (PITCHER_APP_CANDIDATE_MODELS) their count, platoon and plate
location inputs.

The reference (models/reference_profile.json) holds aggregates only: per-input quantiles and
decile bins, the training class mix, low-confidence and AutoPitchType disagreement rates (under
rule iii at the top level, under the live argmax rule in classifier.argmax), team codes, and for
the candidates' extra inputs the same profiles plus each input's own share outside its p1 to p99.
scripts/build_reference.py writes it; the app's Data Diagnostics page and scripts/check_drift.py
read it through run_checks().
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import candidate_models
import pitch_model

REFERENCE = Path(__file__).resolve().parent / "models" / "reference_profile.json"

MIN_MONITOR_N = 200          # pitches; below this a check reports its n and no status
RANGE_WARN, RANGE_ALERT = 0.05, 0.10            # share outside the training 1st to 99th percentile
PSI_WARN, PSI_ALERT = 0.10, 0.25                # population stability index, 10 training-decile bins
CLASS_TVD_WARN, CLASS_TVD_ALERT = 0.10, 0.20    # total variation distance of the predicted class mix
LOWCONF_WARN, LOWCONF_ALERT = 0.05, 0.10        # low-confidence rate minus the training rate
AUTO_WARN, AUTO_ALERT = 0.05, 0.10              # AutoPitchType disagreement minus the training rate
UNSEEN_TEAM_WARN, UNSEEN_TEAM_ALERT = 0.10, 0.50  # share of pitches from team codes not in training
QUANTILES = [1, 5, 10, 25, 50, 75, 90, 95, 99]
AUTO_CLASS = {"Four-Seam": "FB", "Sinker": "FB", "Cutter": "CT", "Slider": "SL", "Curveball": "CB",
              "Changeup": "CH", "Splitter": "CH"}  # portal TRACKMAN_AUTO


# ── reference side ───────────────────────────────────────────────────────────
def profile(x) -> dict:
    """Quantiles and decile-bin shares of one numeric input (non-finite values dropped)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    edges = np.unique(np.percentile(x, range(10, 100, 10)))
    share = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x)
    return {"n": int(len(x)), "quantiles": dict(zip(map(str, QUANTILES), np.percentile(x, QUANTILES).tolist())),
            "edges": edges.tolist(), "share": share.tolist()}


def load_reference(path: Path = REFERENCE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ── loaded side ──────────────────────────────────────────────────────────────
def read_trackman(path) -> pd.DataFrame:
    """A TrackMan CSV with the app's capitalized headers, as the models score it."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip().capitalize() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    if "Pitcherthrows" in df.columns:
        df["Pitcherthrows"] = df["Pitcherthrows"].replace({"R": "Right", "L": "Left"})
    return df.reset_index(drop=True)


def missing_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in list(pitch_model.TM.values()) + ["Pitcherthrows"] if c not in df.columns]


def psi(ref: dict, x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    a = np.bincount(np.searchsorted(ref["edges"], x, side="right"), minlength=len(ref["edges"]) + 1) / len(x)
    a, e = np.clip(a, 1e-4, None), np.clip(np.asarray(ref["share"]), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def outside_share(ref: dict, x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.mean((x < ref["quantiles"]["1"]) | (x > ref["quantiles"]["99"])))


def status(value: float, warn: float, alert: float, n: int) -> str:
    if n < MIN_MONITOR_N:
        return f"n < {MIN_MONITOR_N}"
    return "alert" if value > alert else "warn" if value > warn else "ok"


def _mix(labels: pd.Series, classes: list[str]) -> dict:
    return labels.value_counts(normalize=True).reindex(classes, fill_value=0.0).to_dict()


def run_checks(df: pd.DataFrame, models: dict, ref: dict) -> pd.DataFrame:
    """One row per check: group, check, loaded value, training value, n pitches, n pitchers, status."""
    rows = []
    add = lambda g, c, v, t, n, p, s: rows.append(  # noqa: E731
        {"Group": g, "Check": c, "Loaded": v, "Training": t, "Pitches": n, "Pitchers": p, "Status": s})
    clf, cref = models["classifier"], ref["classifier"]
    rates = cref if pitch_model.rule_iii() else cref["argmax"]  # training rates under the shown-class rule in use
    pid = df["Pitcherid"] if "Pitcherid" in df.columns else df.get("Pitcher", pd.Series("?", index=df.index))

    f = pitch_model.classifier_frame(df, clf["features"])
    n, p = len(f), int(f["pitcher"].nunique()) if len(f) else 0
    for c in clf["features"]:
        r = cref["inputs"][c]
        x = f[c].to_numpy(float) if n else np.array([])
        if n:
            add("Classifier input", f"{c}: share outside training p1 to p99", outside_share(r, x), 0.02, n, p,
                status(outside_share(r, x), RANGE_WARN, RANGE_ALERT, n))
            add("Classifier input", f"{c}: PSI", psi(r, x), 0.0, n, p, status(psi(r, x), PSI_WARN, PSI_ALERT, n))

    cls = pitch_model.classify(df, clf)
    scored = cls["Pitch_confidence"].notna()
    ns, ps = int(scored.sum()), int(pid[scored].nunique())
    if ns:
        mix = _mix(cls.loc[scored, "Pitch_class"], clf["classes"])
        tvd = 0.5 * sum(abs(mix[k] - rates["class_mix"][k]) for k in clf["classes"])
        add("Classifier output", "predicted class mix: total variation distance", tvd, 0.0, ns, ps,
            status(tvd, CLASS_TVD_WARN, CLASS_TVD_ALERT, ns))
        for k in clf["classes"]:
            add("Classifier output", f"share predicted {k}", mix[k], rates["class_mix"][k], ns, ps, "-")
        low = float(cls.loc[scored, "Low_confidence"].mean())
        add("Classifier output", f"low-confidence rate (shown-class probability < {clf['low_conf']})", low,
            rates["low_conf_rate"], ns, ps, status(low - rates["low_conf_rate"], LOWCONF_WARN, LOWCONF_ALERT, ns))
        if "Autopitchtype" in df.columns:
            auto = df.loc[scored, "Autopitchtype"].map(AUTO_CLASS)
            both = auto.notna()
            if both.any():
                dis = float((cls.loc[scored, "Pitch_class"][both] != auto[both]).mean())
                nb = int(both.sum())
                add("Classifier output", "disagreement with AutoPitchType", dis, rates["auto_disagree"], nb,
                    int(pid[scored][both].nunique()), status(dis - rates["auto_disagree"], AUTO_WARN, AUTO_ALERT, nb))

    sref, sb = ref["stuff"], models["stuff"]
    sf = (pitch_model.stuff_features(df, cls["Pitch_shape_ref"], cls["Pitch_shape"])
          if not missing_columns(df) and len(df) else None)
    if sf is not None:
        sf = sf[sf[sb["features"]].notna().all(axis=1) & sf["shape"].notna()]
        n2, p2 = len(sf), int(sf["pitcher"].nunique())
        for c in sb["features"]:
            if n2:
                x, r = sf[c].to_numpy(float), sref["inputs"][c]
                add("Stuff+ input", f"{c}: share outside training p1 to p99", outside_share(r, x), 0.02, n2, p2,
                    status(outside_share(r, x), RANGE_WARN, RANGE_ALERT, n2))
                add("Stuff+ input", f"{c}: PSI", psi(r, x), 0.0, n2, p2, status(psi(r, x), PSI_WARN, PSI_ALERT, n2))
        st = pitch_model.stuff_plus(df, cls["Pitch_shape_ref"], sb, cls["Pitch_shape"])
        fam = cls["Pitch_shape"].map(pitch_model.STUFF_FAMILY)
        for k in sorted(fam.dropna().unique()):
            v = st[fam.eq(k)].dropna()
            if len(v):
                add("Stuff+ output", f"{k} Stuff+ mean (SD)", f"{v.mean():.1f} ({v.std():.1f})", "100.0 (10.0)",
                    len(v), int(pid[v.index].nunique()), "-")

    if {"whiff_b2", "rv_b"} & set(models):  # candidates on: their inputs beyond physics (SERVING.md)
        cx, cref2 = candidate_models.context_inputs(df), ref["candidates"]["inputs"]
        for c in candidate_models.CONTEXT_INPUTS:
            ok = np.isfinite(cx[c].to_numpy(float))
            n3, r = int(ok.sum()), cref2[c]
            if n3:
                x, p3 = cx.loc[ok, c].to_numpy(float), int(pid[ok].nunique())
                users = ", ".join(spec for part, (_, _, spec) in candidate_models.BUNDLES.items()
                                  if c in candidate_models.FEATURES[part])
                add("Candidate input", f"{c} ({users}): share outside reference p1 to p99", outside_share(r, x),
                    r["outside_share"], n3, p3, status(outside_share(r, x), RANGE_WARN, RANGE_ALERT, n3))
                add("Candidate input", f"{c} ({users}): PSI", psi(r, x), 0.0, n3, p3,
                    status(psi(r, x), PSI_WARN, PSI_ALERT, n3))

    if "Pitcherteam" in df.columns:
        team = df["Pitcherteam"].astype(str)
        unseen = ~team.isin(cref["teams"])
        share = float(unseen.mean()) if len(df) else 0.0
        add("Population", "share of pitches from team codes not in training", share, 0.0, len(df),
            int(pid.nunique()), status(share, UNSEEN_TEAM_WARN, UNSEEN_TEAM_ALERT, len(df)))
        add("Population", "team codes not in training", ", ".join(sorted(team[unseen].unique())) or "none",
            ", ".join(cref["teams"]), int(unseen.sum()), int(pid[unseen].nunique()), "-")
    return pd.DataFrame(rows)


def rule_note() -> str:
    """The Data Diagnostics line naming the shown-class rule the classifier output checks use."""
    labels = ("rule iii pitch labels (the highest log-probability after a fixed per-class offset)"
              if pitch_model.rule_iii() else "argmax pitch labels (the most probable class)")
    return (f"Classifier output checks (predicted class mix, low-confidence rate, AutoPitchType disagreement) "
            f"use {labels} and compare with the training rates under the same rule.")


def overall(table: pd.DataFrame) -> str:
    s = set(table["Status"]) if len(table) else set()
    return "alert" if "alert" in s else "warn" if "warn" in s else "ok"
