"""Bundled models load under the pinned scikit-learn without a version mismatch, and the models
re-serialized from scikit-learn 1.5.1 pickles predict exactly what the 1.5.1 runtime predicted
on the bundled TrackMan file (tests/fixtures/sklearn151_predictions.csv.gz). Those predictions
were made on inputs built from the 2916c01 pitch shapes, so the inputs here use the same shapes
(tests/fixtures/model_outputs.csv.gz)."""
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import InconsistentVersionWarning

import golden

FIXTURE = golden.APP / "tests" / "fixtures" / "sklearn151_predictions.csv.gz"
STUFF = ["start_speed", "spin_rate", "extension", "az", "ax", "x0", "z0", "speed_diff", "az_diff",
         "ax_diff", "is_fastball"]
RESERIALIZED = ["NCAA_STUFF_PLUS_24", "NCAA_STUFF_PLUS_ALL", "NCAA_WHIFF", "whiff_model_grouped_training",
                "rv_with_plateloc"]


@pytest.mark.parametrize("name", RESERIALIZED + ["pitch_classifier", "stuff_plus"])
def test_loads_without_version_mismatch(name):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        joblib.load(golden.APP / "models" / f"{name}.joblib")
    assert not [x for x in w if issubclass(x.category, InconsistentVersionWarning)]


@pytest.mark.skipif(not golden.RAW.exists(), reason="TrackMan sample not present")
def test_reserialized_models_match_sklearn_151_predictions():
    want = pd.read_csv(FIXTURE, float_precision="round_trip")
    df = golden.load_sample()
    assert want["PitchUID"].tolist() == df["Pitchuid"].tolist()
    shapes = pd.read_csv(golden.FIXTURE)
    assert shapes["PitchUID"].tolist() == df["Pitchuid"].tolist()
    f = golden.pitch_model.stuff_features(df, shapes["Pitch_shape"])
    ms = f[STUFF].notna().all(axis=1)
    x = golden.rv_inputs(df, f)
    mr = x.notna().all(axis=1)
    for name in RESERIALIZED:
        m = golden.load(f"{name}.joblib")
        if name == "NCAA_WHIFF":
            got = m.predict_proba(f.loc[ms, STUFF].astype(float))
            exp = want.loc[ms, [c for c in want.columns if c.startswith("NCAA_WHIFF_p")]].to_numpy()
        elif name == "rv_with_plateloc":
            got, exp = m.predict(x.loc[mr, golden.RV_FEATURES]), want.loc[mr, name].to_numpy()
        else:
            got, exp = m.predict(f.loc[ms, STUFF].astype(float)), want.loc[ms, name].to_numpy()
        assert np.array_equal(np.asarray(got, float), exp), name
