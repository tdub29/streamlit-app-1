"""Candidate models for xWhiff and the plate-location run-value surface, and the app switches.

Development candidates (no confirmation window has run): xWhiff b2 and plate-location b, fit
and scored by baseball/src/portal/app_model_improve.py (corrected-count re-runs, portal commits
333e707 and 09e0277), plus copy and display changes. SERVING.md is the serving contract.
The ship configuration (SHIPPED, Trevor's yes of 2026-12-21) turns on the model, copy and label
switches unless the environment sets them; every other switch is off unless set to 1. Forced off,
the app shows every live page, value and name as main 2916c01 does (with additions only), and this
module's models are never loaded.

    PITCHER_APP_CANDIDATE_MODELS=1    xWhiff% uses b2 and the location surface uses b
    PITCHER_APP_RV_LOCATION_COPY=1    location page retitled with the model-association caption
    PITCHER_APP_STUFF_LABEL=1         the Stuff+ grade is named "Stuff+", with a method credit
    PITCHER_APP_SMALL_SAMPLE_BLANK=1  Stuff+ and xRV/100 means over fewer than 30 pitches blanked
    PITCHER_APP_REVIEW_DISPLAY=1      review-fixes layouts of the Pitch Classification caption and
                                      flagged table, Stuff+ Over Time and the report release point
(PITCHER_APP_RULE_III lives in pitch_model.)
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS = Path(__file__).resolve().parent / "models"
MODEL_SWITCH = "PITCHER_APP_CANDIDATE_MODELS"
COPY_SWITCH = "PITCHER_APP_RV_LOCATION_COPY"
LABEL_SWITCH = "PITCHER_APP_STUFF_LABEL"
BLANK_SWITCH = "PITCHER_APP_SMALL_SAMPLE_BLANK"
DISPLAY_SWITCH = "PITCHER_APP_REVIEW_DISPLAY"

# part: (file, sha256, spec), byte-identical to validation/app_model_improve/<part>/candidate.joblib
BUNDLES = {
    "whiff": ("candidate_xwhiff_b2.joblib",
              "2363341faa7ab406836b60f9c6d78049a109262d50f0c7a5e7d69bf48f35777e", "b2"),
    "rv": ("candidate_rv_location_b.joblib",
           "77bd6926a6c457ca6f7ad7c6b6132d7336055b6658b5322a33ea2a7c79e12b30", "b"),
}
PHYSICS = ["start_speed", "spin_rate", "extension", "az", "ax", "x0", "z0"]
FEATURES = {
    "whiff": PHYSICS + ["speed_diff", "az_diff", "ax_diff", "is_fastball", "balls", "strikes", "same_side"],
    "rv": PHYSICS + ["PX", "PZ", "same_side", "balls", "strikes"],
}
# Inputs beyond pitch physics (b reads all five, b2 the last three); the drift monitor checks them.
CONTEXT_INPUTS = ["PX", "PZ", "same_side", "balls", "strikes"]

LOCATION_TITLE = "Predicted run value by location"
LOCATION_CAPTION = (
    "Predicted run value (batter view: lower is better for the pitcher) at each plate location for "
    "this pitch's typical shape. This is a model association, not validated, and it does not show "
    "that aiming at a spot changes results."
)
# "TJStuff+" names Thomas Nestico's MLB model; this app's Stuff+ only follows its method. The live
# app's names for the grade, by where they show; the label switch replaces each with STUFF_NAME.
STUFF_NAME = "Stuff+"
LIVE_STUFF_NAMES = {"table": "TJStuff+", "colorbar": "TJ Stuff+", "classification": "Stuff_plus",
                    "raw": "tj_stuff_plus"}
STUFF_CREDIT = (
    "Stuff+ follows the method of Thomas Nestico's tjStuff+ (github.com/tnestico/tjstuff_plus), an MLB "
    "model of a pitch's expected run value from its physical characteristics. This version is trained "
    "on NCAA pitches and scaled to mean 100, SD 10 within pitch family."
)


# Ship configuration: on unless the environment sets the variable (rollback without code: set it to
# 0). Every other switch is on only when set to "1" (surrounding whitespace ignored).
SHIPPED = (MODEL_SWITCH, COPY_SWITCH, LABEL_SWITCH)


def enabled(switch: str = MODEL_SWITCH) -> bool:
    value = os.environ.get(switch)
    return switch in SHIPPED if value is None else value.strip() == "1"


def stuff_names() -> dict:
    """The grade's display names: the live app's, or STUFF_NAME under the label switch (the Raw Data
    column then keeps the frame's own name, Stuff_plus)."""
    if not enabled(LABEL_SWITCH):
        return dict(LIVE_STUFF_NAMES)
    return {k: "Stuff_plus" if k == "raw" else STUFF_NAME for k in LIVE_STUFF_NAMES}


def load(part: str) -> dict:
    """The candidate bundle, refused unless its bytes and feature list match the contract."""
    name, digest, spec = BUNDLES[part]
    path = MODELS / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{name} does not match its pinned sha256.")
    bundle = joblib.load(path)
    if bundle.get("part") != part or bundle.get("spec") != spec or [str(f) for f in bundle["features"]] != FEATURES[part]:
        raise ValueError(f"{name} is not the {part} {spec} bundle in SERVING.md.")
    return bundle


def platoon(batter: pd.Series, pitcher: pd.Series) -> pd.Series:
    """1.0 when batter and pitcher hands match, 0.0 when they differ, NaN when either is not L/R
    (first letter, so "R" and "Right" agree). Copy of portal app_model_improve.platoon."""
    batter = batter.astype("string").str.strip().str[0].str.upper()
    pitcher = pitcher.astype("string").str.strip().str[0].str.upper()
    valid = batter.isin(("L", "R")) & pitcher.isin(("L", "R"))
    return pd.Series(np.where(valid, batter.eq(pitcher).fillna(False).astype(float), np.nan), index=batter.index)


def context_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """CONTEXT_INPUTS as served: plate location mirrored for LHP (as golden.rv_inputs), platoon and
    count. A column the file lacks leaves its input missing on every row."""
    get = lambda c: (pd.to_numeric(df[c], errors="coerce") if c in df.columns  # noqa: E731
                     else pd.Series(np.nan, index=df.index)).to_numpy(float)
    lhp = df["Pitcherthrows"].eq("Left").to_numpy() if "Pitcherthrows" in df.columns else np.zeros(len(df), bool)
    side = (platoon(df["Batterside"], df["Pitcherthrows"]) if {"Batterside", "Pitcherthrows"} <= set(df.columns)
            else pd.Series(np.nan, index=df.index))
    return pd.DataFrame({"PX": np.where(lhp, -1, 1) * get("Platelocside"), "PZ": get("Platelocheight"),
                         "same_side": side.to_numpy(float), "balls": get("Balls"), "strikes": get("Strikes")},
                        index=df.index)


def whiff_inputs(df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """b2 inputs: the 11 Stuff+ inputs from pitch_model.stuff_features (f) plus count and platoon."""
    return f[FEATURES["whiff"][:11]].astype(float).join(context_inputs(df))[FEATURES["whiff"]]


def rv_inputs(df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """b inputs: seven physics inputs from stuff_features (f), plate location, platoon and count."""
    return f[PHYSICS].astype(float).join(context_inputs(df))[FEATURES["rv"]]


def predict(bundle: dict, x: pd.DataFrame) -> pd.Series:
    """Per-row prediction (b2: whiff probability given a swing; b: run value per pitch, batter
    view). NaN where any input is missing or the count is not a real count, never imputed."""
    feats = FEATURES[bundle["part"]]
    v = x[feats].astype(float)
    ok = np.isfinite(v.to_numpy()).all(axis=1) & v["balls"].isin(range(4)) & v["strikes"].isin(range(3))
    out = pd.Series(np.nan, index=x.index, dtype=float)
    if ok.any():
        est = bundle["estimator"]
        rows = v.loc[ok]
        out.loc[ok] = est.predict_proba(rows)[:, 1] if bundle["part"] == "whiff" else est.predict(rows)
    return out


def xwhiff(df: pd.DataFrame, ref_shape: pd.Series, shape: pd.Series, bundle: dict) -> pd.Series:
    """The b2 xWhiff per pitch for raw TrackMan rows (the app's capitalized headers)."""
    import pitch_model
    return predict(bundle, whiff_inputs(df, pitch_model.stuff_features(df, ref_shape, shape)))


def location_surface(bundle: dict, physics: dict, counts: pd.Series, px: np.ndarray, pz: np.ndarray,
                     same_side: int) -> pd.DataFrame:
    """b over a PX x PZ grid at fixed physics, averaged over a count mix (index (balls, strikes),
    weights summing to 1)."""
    grid = pd.DataFrame([(a, b) for a in px for b in pz], columns=["PX", "PZ"])
    value = np.zeros(len(grid))
    for (balls, strikes), w in counts.items():
        x = grid.assign(**physics, same_side=float(same_side), balls=float(balls), strikes=float(strikes))
        value += w * predict(bundle, x).to_numpy()
    return grid.assign(run_value=value)


def count_mix(df: pd.DataFrame) -> pd.Series:
    """Share of each real count among the rows (Balls 0-3, Strikes 0-2); 0-0 alone if none."""
    c = context_inputs(df)
    c = c[c["balls"].isin(range(4)) & c["strikes"].isin(range(3))]
    if c.empty:
        return pd.Series([1.0], index=pd.MultiIndex.from_tuples([(0.0, 0.0)]))
    return c.groupby(["balls", "strikes"]).size() / len(c)
