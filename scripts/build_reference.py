"""Write models/reference_profile.json from the models' training data (aggregates only).

Needs the portal checkout (tdub29/portal-app) and its gitignored TrackMan and TruMedia
exports: the classifier's training rows come from portal.pitch_classifier.prepare(load_trackman()),
the Stuff+ scale reference rows from portal.stuff_velo.load(). The classifier's predicted class mix,
low-confidence and AutoPitchType rates are stored under rule iii at the top level and under the
live argmax rule in classifier.argmax (pitch_model.decide, SERVING.md). The candidates block profiles
the candidate models' inputs beyond physics (candidate_models.CONTEXT_INPUTS) on the same Stuff+
scale reference export, built as the candidates were scored on it.

    python scripts/build_reference.py --portal ..
    python scripts/build_reference.py --portal .. --add-only   # add the blocks below, keep the rest

--add-only keeps every block of the existing file and writes only classifier.argmax and candidates,
after checking that the rule iii rates recomputed from today's rows equal the stored ones. A full
rebuild reads today's portal loaders: the Stuff+ block would move to the corrected 2025 count
parse, which changes the served Data Diagnostics page.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import candidate_models  # noqa: E402
import monitoring  # noqa: E402
import pitch_model  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


RATES = ("class_mix", "low_conf_rate", "auto_disagree")


def _portal(portal: Path):
    sys.path.insert(0, str(portal / "src"))
    from portal import pitch_classifier as pc, stuff_velo as sv
    return pc, sv


def _model(name: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(APP / "models" / name)


def classifier_rows(pc) -> pd.DataFrame:
    raw = pc._read_union(pc.TRACKMAN_FILES, "PitchUID")
    t = pc.load_trackman()
    t["team"] = raw["PitcherTeam"].astype(str).to_numpy()
    return pc.prepare(t)


def mix(y, classes) -> dict:
    return {k: float(np.mean(y == k)) for k in classes}


def rates(tr: pd.DataFrame, clf: dict, offsets: bool) -> dict:
    """Predicted class mix, low-confidence rate and AutoPitchType disagreement on the training rows
    under one shown-class rule (offsets True: rule iii; False: argmax)."""
    proba = clf["model"].predict_proba(tr[clf["features"]].to_numpy())
    top, _ = pitch_model.decide(proba, clf["classes"], offsets)
    pred, conf = np.array(clf["classes"])[top], proba[np.arange(len(top)), top]
    auto = tr["auto"].notna().to_numpy()
    return {"class_mix": mix(pred, clf["classes"]), "low_conf_rate": float(np.mean(conf < clf["low_conf"])),
            "auto_disagree": float(np.mean(pred[auto] != tr["auto"].to_numpy()[auto]))}


def candidates(s: pd.DataFrame, portal: Path) -> dict:
    """CONTEXT_INPUTS on the Stuff+ scale reference rows as app_model_improve serves them to the
    candidates: PX is minus the LHP-mirrored TruMedia PX, platoon from batter and pitcher hand."""
    x = pd.DataFrame({"PX": -pd.to_numeric(s["PX"], errors="coerce"), "PZ": pd.to_numeric(s["PZ"], errors="coerce"),
                      "same_side": candidate_models.platoon(s["batterHand"], s["pitcherHand"]),
                      "balls": s["balls"], "strikes": s["strikes"]}).astype(float)
    inputs = {c: monitoring.profile(x[c]) for c in candidate_models.CONTEXT_INPUTS}
    for c, prof in inputs.items():  # the reference's own share outside its p1 to p99 (0 for a count)
        prof["outside_share"] = monitoring.outside_share(prof, x[c])
    commit = subprocess.run(["git", "-C", str(portal), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return {"n_pitches": int(len(s)), "n_pitchers": int(s["pitcherId"].nunique()),
            "loader": f"portal.stuff_velo.load at portal {commit}", "inputs": inputs}


def add_only(portal: Path, ref: dict) -> dict:
    """The existing reference with classifier.argmax and candidates (re)computed; every other block
    kept as is."""
    pc, sv = _portal(portal)
    clf, tr = _model(pitch_model.CLASSIFIER_FILE), classifier_rows(pc)
    if len(tr) != ref["classifier"]["n_pitches"] or rates(tr, clf, True) != {k: ref["classifier"][k] for k in RATES}:
        raise SystemExit("The classifier training rows no longer give the stored rule iii rates; run a full rebuild.")
    ref["classifier"]["argmax"] = rates(tr, clf, False)
    ref["candidates"] = candidates(sv.load(), portal)
    return ref


def build(portal: Path) -> dict:
    pc, sv = _portal(portal)
    clf, stuff = _model(pitch_model.CLASSIFIER_FILE), _model(pitch_model.STUFF_FILE)
    tr = classifier_rows(pc)

    s = sv.load()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rv = stuff["model"].predict(s[stuff["features"]])
    splus = sv.scale_by_type(rv, s["pitch_type"], stuff["type_scale"])
    fam = sv._family(s["pitch_type"])

    files = [*pc.TRACKMAN_FILES, *sv.FILES, "pitcher-app/data/raw/run_values.csv"]
    return {
        "classifier": {
            "n_pitches": int(len(tr)), "n_pitchers": int(tr["pitcher"].nunique()),
            "dates": [str(tr["date"].min().date()), str(tr["date"].max().date())],
            "inputs": {c: monitoring.profile(tr[c]) for c in clf["features"]},
            **rates(tr, clf, True), "argmax": rates(tr, clf, False),
            "tag_mix": mix(tr["label"].to_numpy(), clf["classes"]),
            "auto_n": int(tr["auto"].notna().sum()),
            "teams": sorted(tr["team"].unique().tolist()),
        },
        "stuff": {
            "n_pitches": int(len(s)), "n_pitchers": int(s["pitcherId"].nunique()),
            "inputs": {c: monitoring.profile(s[c]) for c in stuff["features"]},
            "stuff_plus": {k: monitoring.profile(splus[fam == k]) for k in sorted(set(fam))},
        },
        "candidates": candidates(s, portal),
        "sources": {f: sha256(portal / f) for f in files if (portal / f).exists()}
                   | {f"models/{m}": sha256(APP / "models" / m)
                      for m in (pitch_model.CLASSIFIER_FILE, pitch_model.STUFF_FILE)},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--portal", type=Path, default=APP.parent, help="portal-app checkout root")
    ap.add_argument("--out", type=Path, default=monitoring.REFERENCE)
    ap.add_argument("--add-only", action="store_true", help="keep the existing blocks; write only the added ones")
    a = ap.parse_args()
    ref = add_only(a.portal.resolve(), monitoring.load_reference(a.out)) if a.add_only else build(a.portal.resolve())
    a.out.write_text(json.dumps(ref, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(a.out, ref["classifier"]["n_pitches"], ref["stuff"]["n_pitches"], sha256(a.out))
