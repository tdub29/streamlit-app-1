"""Pitch classifier + Stuff+ scoring for the TORERO PITCHING app.

Both models are trained in the baseball repo (tdub29/portal-app, src/portal/
pitch_classifier.py and src/portal/stuff_velo.py) and exported as joblib bundles into
models/. The feature code below is a copy of that repo's, kept in step by hand: the
classifier uses label-free fastball-relative features with LHP mirroring; the shown class is
the highest probability, as on the live app, or under the rule iii candidate
(PITCHER_APP_RULE_III=1, SERVING.md) the highest log-probability plus a fixed per-class offset
(DECISION_OFFSETS); then a per-pitcher shape split (four-seam/sinker, slider/sweeper,
changeup/splitter). Stuff+ takes each pitcher's fastball reference from the shapes of the
highest-probability class (no offsets).

Inputs are TrackMan rows with the app's capitalized headers (Relspeed, Spinrate,
Spinaxis, Inducedvertbreak, Horzbreak, Relheight, Relside, Extension, Pitcherthrows).
Rows that cannot be scored come back as "unclassified" with NaN Stuff+, never an error.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

CLASSIFIER_FILE = "pitch_classifier.joblib"
STUFF_FILE = "stuff_plus.joblib"

APP_NAME = {"4S": "fastball", "SI": "sinker", "CT": "cutter", "SL": "slider", "SW": "sweeper",
            "CB": "curveball", "CH": "changeup", "FS": "splitter"}
STUFF_FAMILY = {"4S": "FF", "SI": "SI", "CT": "FC", "SL": "SL", "SW": "SL", "CB": "CU",
                "CH": "CH", "FS": "CH"}
TM = {"velo": "Relspeed", "spin": "Spinrate", "axis": "Spinaxis", "ivb": "Inducedvertbreak",
      "hb": "Horzbreak", "rel_h": "Relheight", "rel_s": "Relside", "ext": "Extension"}
RAW = list(TM)
MIN_STUFF_N = 30  # Stuff+ means over fewer pitches than this are not shown
STUFF_LABEL = "Stuff+ vs pitch type"
STUFF_TITLE = "Stuff+ (pitch shape, scaled within pitch type)"
# Rule iii candidate (default off): added to each class's log-probability before the argmax that
# picks the shown class. Off, the shown class is the plain argmax. The probabilities are the model's.
RULE_III_SWITCH = "PITCHER_APP_RULE_III"
DECISION_OFFSETS = {"FB": 0.0, "CT": 0.5, "SL": -0.5, "CB": 0.25, "CH": 0.5}


def rule_iii() -> bool:
    """PITCHER_APP_RULE_III is "1" (the same test as candidate_models.enabled)."""
    return os.environ.get(RULE_III_SWITCH, "").strip() == "1"


# ── features (copy of portal.pitch_classifier) ───────────────────────────────
def mirror_lhp(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lhp = out["throws"].eq("Left")
    out["is_lhp"] = lhp.astype(int)
    out.loc[lhp, "hb"] = -out.loc[lhp, "hb"]
    out.loc[lhp, "rel_s"] = -out.loc[lhp, "rel_s"]
    out.loc[lhp, "axis"] = (360 - out.loc[lhp, "axis"]) % 360
    return out


def add_fastball_diffs(df: pd.DataFrame, pct: float = 0.85) -> pd.DataFrame:
    out = df.copy()
    cols = ["velo", "spin", "axis", "ivb", "hb", "rel_h", "rel_s", "ext"]
    cut = out.groupby("pitcher")["velo"].transform(lambda v: v.quantile(pct))
    ref = out[out["velo"] >= cut].groupby("pitcher")[cols].median().reindex(out["pitcher"]).to_numpy()
    for i, c in enumerate(cols):
        if c != "spin":
            out[f"d_{c}"] = out[c].to_numpy() - ref[:, i]
    out["d_spin"] = out["spin"].to_numpy() - ref[:, 1]
    out["d_axis"] = (out["d_axis"] + 180) % 360 - 180
    out["spin_ratio"] = np.log(out["spin"].to_numpy() / ref[:, 1])
    out["velo_pct"] = out.groupby("pitcher")["velo"].rank(pct=True)
    rad = np.radians(out["axis"])
    out["axis_sin"], out["axis_cos"] = np.sin(rad), np.cos(rad)
    ang = np.arctan2(out["ivb"], out["hb"])
    out["mov_sin"], out["mov_cos"] = np.sin(ang), np.cos(ang)
    out["mov_mag"] = np.hypot(out["ivb"], out["hb"])
    return out


SUBTYPE_RULES = {
    "FB": (lambda d: d["hb"] - d["ivb"], 0.0, "SI", "4S"),
    "SL": (lambda d: -d["hb"], 10.0, "SW", "SL"),
    "CH": (lambda d: -d["spin_ratio"], -np.log(0.65), "FS", "CH"),
}


def shape_subtype(cls: pd.Series, df: pd.DataFrame, min_n: int = 20) -> pd.Series:
    from sklearn.mixture import GaussianMixture
    out = cls.astype(object).copy()
    for c, (val, thr, hi, lo) in SUBTYPE_RULES.items():
        sub = df[cls.eq(c)]
        v = val(sub)
        for _, idx in sub.groupby("pitcher").groups.items():
            x = v.loc[idx].to_numpy().reshape(-1, 1)
            name = lambda m: np.where(m >= thr, hi, lo)  # noqa: E731
            out.loc[idx] = name(np.median(x))
            if len(x) < min_n:
                continue
            g1 = GaussianMixture(1, random_state=0).fit(x)
            g2 = GaussianMixture(2, random_state=0).fit(x)
            mu, sd = g2.means_.ravel(), np.sqrt(g2.covariances_.ravel())
            if (g2.bic(x) < g1.bic(x) - 10 and g2.weights_.min() >= 0.1
                    and abs(mu[0] - mu[1]) > 2 * sd.max() and name(mu[0]) != name(mu[1])):
                out.loc[idx] = name(mu[g2.predict(x)])
    return out


# ── scoring ──────────────────────────────────────────────────────────────────
def _empty(index) -> pd.DataFrame:
    obj = lambda v: pd.Series(v, index=index, dtype=object)  # noqa: E731  (strings land here)
    num = lambda: pd.Series(np.nan, index=index, dtype=float)  # noqa: E731
    return pd.DataFrame({"Pitch_class": obj(None), "Pitch_shape": obj(None), "Pitchtype": obj("unclassified"),
                         "Pitch_confidence": num(),
                         "Low_confidence": pd.Series(False, index=index, dtype=bool),
                         "Pitch_shape_2": obj(None), "Pitchtype_2": obj(None), "Pitch_confidence_2": num(),
                         "Pitch_shape_ref": obj(None)},
                        index=index)


def classifier_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Classifier inputs for every scoreable row (rows that cannot be scored are dropped)."""
    need = list(TM.values()) + ["Pitcherthrows"]
    if any(c not in df.columns for c in need) or df.empty:
        return pd.DataFrame(columns=features)
    pid = df["Pitcherid"] if "Pitcherid" in df.columns else df.get("Pitcher", pd.Series("?", index=df.index))
    f = pd.DataFrame({k: pd.to_numeric(df[v], errors="coerce") for k, v in TM.items()})
    f["pitcher"] = pid.astype(str).to_numpy()
    f["throws"] = df["Pitcherthrows"].replace({"R": "Right", "L": "Left"}).to_numpy()
    ok = f[RAW].notna().all(axis=1) & f["velo"].between(50, 105) & (f["spin"] > 0) & f["throws"].isin(["Left", "Right"])
    if not ok.any():
        return pd.DataFrame(columns=features)
    f = add_fastball_diffs(mirror_lhp(f[ok]))
    return f[f[features].notna().all(axis=1)]


def rule_shape(cls: pd.Series, f: pd.DataFrame) -> pd.Series:
    """Shape of each pitch from its own value under SUBTYPE_RULES (no per-pitcher split)."""
    out = cls.astype(object).copy()
    for c, (val, thr, hi, lo) in SUBTYPE_RULES.items():
        m = cls.eq(c)
        if m.any():
            out[m] = np.where(val(f[m]) >= thr, hi, lo)
    return out


def decide(proba: np.ndarray, classes, offsets: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Column index of the shown class and of the runner-up (first column wins a tie). With offsets
    (default: rule_iii()), the highest and second highest log-probability plus DECISION_OFFSETS;
    without, the highest and second highest probability."""
    if rule_iii() if offsets is None else offsets:
        score = np.log(np.clip(proba, 1e-12, 1)) + np.array([DECISION_OFFSETS[c] for c in classes])
    else:
        score = np.array(proba, dtype=float)  # a copy: the runner-up step writes into it
    top = score.argmax(1)
    score[np.arange(len(score)), top] = -np.inf
    return top, score.argmax(1)


def classify(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Per-pitch class (decide(): argmax, or rule iii when switched on), shape, app pitch name, the
    shown class's probability and the low-confidence flag (that probability under
    bundle["low_conf"]), plus the runner-up class
    (shape from the pitch's own value) and its probability. Pitch_shape_ref is the shape of the
    highest-probability class (no offsets): the Stuff+ fastball reference (stuff_features shape)."""
    out = _empty(df.index)
    f = classifier_frame(df, bundle["features"])
    if f.empty:
        return out
    proba = bundle["model"].predict_proba(f[bundle["features"]].to_numpy())
    classes = np.array(bundle["classes"])
    top, second = decide(proba, classes)
    rows = np.arange(len(proba))
    cls = pd.Series(classes[top], index=f.index)
    shape = shape_subtype(cls, f)
    shape2 = rule_shape(pd.Series(classes[second], index=f.index), f)
    out.loc[f.index, "Pitch_class"] = cls
    out.loc[f.index, "Pitch_shape"] = shape
    out.loc[f.index, "Pitchtype"] = shape.map(APP_NAME)
    out.loc[f.index, "Pitch_confidence"] = proba[rows, top]
    out.loc[f.index, "Low_confidence"] = proba[rows, top] < bundle["low_conf"]
    out.loc[f.index, "Pitch_shape_2"] = shape2
    out.loc[f.index, "Pitchtype_2"] = shape2.map(APP_NAME)
    out.loc[f.index, "Pitch_confidence_2"] = proba[rows, second]
    out.loc[f.index, "Pitch_shape_ref"] = shape_subtype(pd.Series(classes[proba.argmax(1)], index=f.index), f)
    return out


def stuff_features(df: pd.DataFrame, shape: pd.Series, score_shape: pd.Series | None = None) -> pd.DataFrame:
    """Stuff+ inputs from TrackMan, with the fastball reference taken from classifier shapes
    (most-used of four-seam/sinker per pitcher, ties to the faster), not AutoPitchType; the app
    passes classify()'s Pitch_shape_ref. score_shape (default: shape; the app passes the shown
    shape) sets is_fastball, so a pitch can be graded as another type while the pitcher's
    fastball reference stays the same."""
    hand = df["Pitcherthrows"].replace({"R": "Right", "L": "Left"})
    lhp = hand.eq("Left").to_numpy()
    f = pd.DataFrame({
        "pitcher": (df["Pitcherid"] if "Pitcherid" in df.columns else df["Pitcher"]).astype(str).to_numpy(),
        "start_speed": pd.to_numeric(df["Relspeed"], errors="coerce").to_numpy(),
        "spin_rate": pd.to_numeric(df["Spinrate"], errors="coerce").to_numpy(),
        "extension": pd.to_numeric(df["Extension"], errors="coerce").to_numpy(),
        "az": pd.to_numeric(df["Inducedvertbreak"], errors="coerce").to_numpy(),
        "ax": pd.to_numeric(df["Horzbreak"], errors="coerce").to_numpy(),
        # TrackMan RelSide (ft) is the negative of the TruMedia RelX (in) the model trained on
        "x0": -pd.to_numeric(df["Relside"], errors="coerce").to_numpy() * 12,
        "z0": pd.to_numeric(df["Relheight"], errors="coerce").to_numpy() * 12,
        "shape": shape.to_numpy()}, index=df.index)
    f["score_shape"] = f["shape"] if score_shape is None else np.asarray(score_shape, dtype=object)
    f.loc[lhp, "ax"] = -f.loc[lhp, "ax"]
    f.loc[lhp, "x0"] = -f.loc[lhp, "x0"]
    fb = f[f["shape"].isin(["4S", "SI"])]
    ref = (fb.groupby(["pitcher", "shape"]).agg(n=("start_speed", "size"), v=("start_speed", "mean"),
                                               az=("az", "mean"), ax=("ax", "mean"))
             .reset_index().sort_values(["n", "v"], ascending=False).drop_duplicates("pitcher")
             .set_index("pitcher"))
    r = ref.reindex(f["pitcher"])
    f["speed_diff"] = f["start_speed"] - r["v"].to_numpy()
    f["az_diff"] = f["az"] - r["az"].to_numpy()
    f["ax_diff"] = f["ax"] - r["ax"].to_numpy()
    f["is_fastball"] = f["score_shape"].isin(["4S", "SI"]).astype(float)
    return f


STUFF_NEED = ["Relspeed", "Spinrate", "Extension", "Inducedvertbreak", "Horzbreak", "Relside",
              "Relheight", "Pitcherthrows"]


def stuff_runs(df: pd.DataFrame, shape: pd.Series, bundle: dict,
               score_shape: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
    """Predicted run value per pitch (delta run expectancy, batter view: lower is better for the
    pitcher) and the shape it was graded as; NaN where the pitch cannot be scored."""
    pred = pd.Series(np.nan, index=df.index, dtype=float)
    if df.empty or any(c not in df.columns for c in STUFF_NEED):
        return pred, pd.Series(None, index=df.index, dtype=object)
    f = stuff_features(df, shape, score_shape)
    feats = bundle["features"]
    ok = f[feats].notna().all(axis=1) & f["shape"].notna() & f["score_shape"].notna()
    if ok.any():
        pred.loc[ok] = bundle["model"].predict(f.loc[ok, feats].astype(float))
    return pred, f["score_shape"]


def stuff_plus(df: pd.DataFrame, shape: pd.Series, bundle: dict,
               score_shape: pd.Series | None = None) -> pd.Series:
    """Stuff+ scaled 100 mean / 10 SD within pitch type on the training reference set."""
    out = pd.Series(np.nan, index=df.index, name="Stuff_plus")
    pred, s = stuff_runs(df, shape, bundle, score_shape)
    ok = pred.notna()
    if not ok.any():
        return out
    fam = s[ok].map(STUFF_FAMILY)
    scale = bundle["type_scale"]
    fallback = scale.get("other", scale["FF"])
    mu = fam.map(lambda k: scale.get(k, fallback)[0]).to_numpy()
    sd = fam.map(lambda k: scale.get(k, fallback)[1]).to_numpy()
    out.loc[ok[ok].index] = 100 - 10 * (pred[ok].to_numpy() - mu) / sd
    return out
