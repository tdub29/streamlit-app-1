"""Score the bundled TrackMan file with every model the app runs, keyed by PitchUID.

The stored fixture (tests/fixtures/model_outputs.csv.gz) was written by this script at
commit 2916c01; tests/test_model_outputs.py rescores with the current code and models: with the
rule iii switch off the outputs equal the fixture, and with it on every difference is checked
against the classifier's decision rule.

    python tests/golden.py --write
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import pitch_model  # noqa: E402

RAW = APP / "data" / "raw" / "usd_baseball_TM_master_file.csv"
FIXTURE = APP / "tests" / "fixtures" / "model_outputs.csv.gz"
RV_FEATURES = ["start_speed", "spin_rate", "extension", "az", "ax", "x0", "z0", "PX", "PZ", "same_side"]


def load_sample() -> pd.DataFrame:
    df = pd.read_csv(RAW, low_memory=False)
    df.columns = [c.strip().capitalize() for c in df.columns]
    df["Pitcherthrows"] = df["Pitcherthrows"].replace({"R": "Right", "L": "Left"})
    return df.reset_index(drop=True)


def load(name: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(APP / "models" / name)


def rv_inputs(df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Per-pitch inputs for rv_with_plateloc in the units the Ideal Pitch Locations page uses."""
    lhp = df["Pitcherthrows"].eq("Left").to_numpy()
    x = pd.DataFrame({c: f[c] for c in ["start_speed", "spin_rate", "extension", "az", "ax", "x0", "z0"]})
    x["PX"] = np.where(lhp, -1, 1) * pd.to_numeric(df["Platelocside"], errors="coerce").to_numpy()
    x["PZ"] = pd.to_numeric(df["Platelocheight"], errors="coerce").to_numpy()
    x["same_side"] = (df["Batterside"].str[0] == df["Pitcherthrows"].str[0]).astype(int).to_numpy()
    return x


def score(df: pd.DataFrame | None = None, models: dict | None = None) -> pd.DataFrame:
    df = load_sample() if df is None else df
    m = models or {k: load(v) for k, v in {"classifier": pitch_model.CLASSIFIER_FILE,
                                           "stuff": pitch_model.STUFF_FILE,
                                           "whiff": "whiff_model_grouped_training.joblib",
                                           "rv": "rv_with_plateloc.joblib"}.items()}
    out = pitch_model.classify(df, m["classifier"])[["Pitch_class", "Pitch_shape", "Pitchtype",
                                                    "Pitch_confidence", "Low_confidence", "Pitch_shape_ref"]].copy()
    out["tj_stuff_plus"] = pitch_model.stuff_plus(df, out["Pitch_shape_ref"], m["stuff"], out["Pitch_shape"])
    f = pitch_model.stuff_features(df, out["Pitch_shape_ref"], out["Pitch_shape"])
    feats = m["stuff"]["features"]
    ok = f[feats].notna().all(axis=1)
    out["xWhiff"] = np.nan
    out.loc[ok, "xWhiff"] = m["whiff"].predict(f.loc[ok, feats])
    x = rv_inputs(df, f)
    okr = x.notna().all(axis=1)
    out["rv_plateloc"] = np.nan
    out.loc[okr, "rv_plateloc"] = m["rv"].predict(x.loc[okr, RV_FEATURES])
    out.insert(0, "PitchUID", df["Pitchuid"].to_numpy())
    return out


if __name__ == "__main__" and "--write" in sys.argv:
    s = score()
    s.to_csv(FIXTURE, index=False, float_format="%.17g")
    print(len(s), s.notna().sum().to_dict())
