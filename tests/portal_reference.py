"""Vendored reference copy of the portal feature code (tdub29/portal-app
src/portal/pitch_classifier.py on branch unreviewed/pitch-models-review-1207; functions as of 92aafb7:
add_fastball_diffs gained a `by` window column (default "pitcher" = unchanged behavior) and
shape_subtype moved its GMM test into bimodal_split, unchanged in behavior), so the app's
hand-kept copy in pitch_model.py is checked in a clean app checkout. Do not edit by hand:
tests/test_portal_parity.py fails when this file and a present portal checkout disagree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["velo", "spin", "axis_sin", "axis_cos", "ivb", "hb", "rel_h", "rel_s", "ext",
            "is_lhp", "d_velo", "d_spin", "d_axis", "d_ivb", "d_hb",
            # added after the 2026-12-02 sweep (linear logit macro-F1 0.619 -> 0.650)
            "d_rel_h", "d_rel_s", "d_ext", "spin_ratio", "velo_pct",
            "mov_sin", "mov_cos", "mov_mag"]

def mirror_lhp(df: pd.DataFrame) -> pd.DataFrame:
    """Flip horizontal features for LHP so arm side / glove side share a sign."""
    out = df.copy()
    lhp = out["throws"].eq("Left")
    out["is_lhp"] = lhp.astype(int)
    out.loc[lhp, "hb"] = -out.loc[lhp, "hb"]
    out.loc[lhp, "rel_s"] = -out.loc[lhp, "rel_s"]
    out.loc[lhp, "axis"] = (360 - out.loc[lhp, "axis"]) % 360  # clock face reflects left-right
    return out

def add_fastball_diffs(df: pd.DataFrame, pct: float = 0.85, by: str = "pitcher") -> pd.DataFrame:
    """Pitcher-relative features vs each pitcher's primary fastball, found WITHOUT labels.

    Reference = per-pitcher median of the pitches at or above that pitcher's 85th
    velocity percentile. Uses all of a pitcher's rows (including untagged ones),
    never the tag, so held-out pitchers get the same treatment at inference time.
    Expects mirrored inputs. `by` names the window column: "pitcher" (all of a pitcher's
    rows, as the app does on a season file) or a pitcher-outing / pitcher-game key.
    """
    out = df.copy()
    cols = ["velo", "spin", "axis", "ivb", "hb", "rel_h", "rel_s", "ext"]
    cut = out.groupby(by)["velo"].transform(lambda v: v.quantile(pct))
    ref = out[out["velo"] >= cut].groupby(by)[cols].median()
    ref = ref.reindex(out[by]).to_numpy()
    for i, c in enumerate(cols):
        if c != "spin":
            out[f"d_{c}"] = out[c].to_numpy() - ref[:, i]
    out["d_spin"] = out["spin"].to_numpy() - ref[:, 1]
    out["d_axis"] = (out["d_axis"] + 180) % 360 - 180  # circular difference
    out["spin_ratio"] = np.log(out["spin"].to_numpy() / ref[:, 1])
    out["velo_pct"] = out.groupby(by)["velo"].rank(pct=True)
    rad = np.radians(out["axis"])
    out["axis_sin"], out["axis_cos"] = np.sin(rad), np.cos(rad)
    ang = np.arctan2(out["ivb"], out["hb"])
    out["mov_sin"], out["mov_cos"] = np.sin(ang), np.cos(ang)
    out["mov_mag"] = np.hypot(out["ivb"], out["hb"])
    out["fb_velo"], out["fb_ivb"], out["fb_hb"] = ref[:, 0], ref[:, 3], ref[:, 4]
    return out


SUBTYPE_RULES = {  # class -> (value used, threshold, name at/above, name below)
    "FB": (lambda d: d["hb"] - d["ivb"], 0.0, "SI", "4S"),        # arm-side run beats rise
    "SL": (lambda d: -d["hb"], 10.0, "SW", "SL"),                 # 10+ in. glove-side sweep
    "CH": (lambda d: -d["spin_ratio"], -np.log(0.65), "FS", "CH"),  # spin under 65% of FB
}

def shape_subtype(cls: pd.Series, df: pd.DataFrame, min_n: int = 20) -> pd.Series:
    """Split merged classes back into shapes, per pitcher, with fixed a-priori thresholds.

    A pitcher's pitches in one class are split only when his own values are bimodal
    (2-component GMM beats 1 by BIC > 10, both components >= 10%, means > 2 SD apart);
    otherwise the whole group takes the name its median falls on. A global threshold
    alone cut single pitches in half (shape silhouette 0.42 vs 0.58 unsplit).
    Expects mirrored HB.
    """
    out = cls.astype(object).copy()
    for c, (val, thr, hi, lo) in SUBTYPE_RULES.items():
        sub = df[cls.eq(c)]
        v = val(sub)
        for _, idx in sub.groupby("pitcher").groups.items():
            x = v.loc[idx].to_numpy()
            name = lambda m: np.where(m >= thr, hi, lo)  # noqa: E731
            out.loc[idx] = name(np.median(x))
            split = bimodal_split(x, name) if len(x) >= min_n else None
            if split is not None:
                out.loc[idx] = split
    return out


def bimodal_split(x: np.ndarray, name) -> np.ndarray | None:
    """Per-pitcher shape names when x is bimodal (BIC margin 10, both >= 10%, means > 2 SD apart), else None."""
    from sklearn.mixture import GaussianMixture
    x = np.asarray(x, float).reshape(-1, 1)
    g1 = GaussianMixture(1, random_state=0).fit(x)
    g2 = GaussianMixture(2, random_state=0).fit(x)
    mu, sd = g2.means_.ravel(), np.sqrt(g2.covariances_.ravel())
    if (g2.bic(x) < g1.bic(x) - 10 and g2.weights_.min() >= 0.1
            and abs(mu[0] - mu[1]) > 2 * sd.max() and name(mu[0]) != name(mu[1])):
        return name(mu[g2.predict(x)])
    return None
