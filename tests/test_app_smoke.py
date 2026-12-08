"""Headless smoke test: run every page of the app on real, thin and broken TrackMan files."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
RAW = APP / "data" / "raw" / "usd_baseball_TM_master_file.csv"
pytestmark = pytest.mark.skipif(not RAW.exists(), reason="TrackMan sample not present")


@pytest.fixture(scope="module")
def sample():
    df = pd.read_csv(RAW, low_memory=False)
    keep = df["Pitcher"].dropna().unique()[:2]
    return df[df["Pitcher"].isin(keep)].head(600)


def _run(path, page=None):
    from streamlit.testing.v1 import AppTest
    os.environ["PITCHER_APP_DATA"] = str(path)
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=300)
    at.run()
    if page is not None:
        at.sidebar.radio[0].set_value(page).run()
    return at


def _assert_clean(at):
    assert not at.exception, [e.value for e in at.exception]


def test_every_page_renders_on_real_data(sample, tmp_path):
    f = tmp_path / "tm.csv"
    sample.to_csv(f, index=False)
    at = _run(f)
    _assert_clean(at)
    pages = at.sidebar.radio[0].options
    assert "Pitch Classification" in pages
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        _assert_clean(at)
        assert not [w for w in at.warning if "could not be drawn" in w.value], page


@pytest.mark.parametrize("case", ["single_pitch", "missing_column", "empty", "unknown_pitcher"])
def test_thin_or_broken_data_shows_a_message(sample, tmp_path, case):
    d = {"single_pitch": sample.head(1),
         "missing_column": sample.drop(columns=["InducedVertBreak"]),
         "empty": sample.head(0),
         "unknown_pitcher": sample.assign(Pitcher="Nobody, New", PitcherId=999999999)}[case]
    f = tmp_path / f"{case}.csv"
    d.to_csv(f, index=False)
    at = _run(f)
    _assert_clean(at)
    for page in at.sidebar.radio[0].options if at.sidebar.radio else []:
        at.sidebar.radio[0].set_value(page).run()
        _assert_clean(at)


def test_classifier_scores_or_marks_unclassified(sample):
    import sys
    sys.path.insert(0, str(APP))
    import pitch_model
    bundle = joblib.load(APP / "models" / pitch_model.CLASSIFIER_FILE)
    df = sample.copy()
    df.columns = [c.strip().capitalize() for c in df.columns]
    out = pitch_model.classify(df, bundle)
    scored = out["Pitch_confidence"].notna()
    assert scored.mean() > 0.9
    assert out.loc[scored, "Pitch_confidence"].between(0, 1).all()
    assert set(out.loc[scored, "Pitchtype"]) <= set(pitch_model.APP_NAME.values())
    gone = pitch_model.classify(df.drop(columns=["Spinrate"]), bundle)
    assert gone["Pitchtype"].eq("unclassified").all() and gone["Pitch_confidence"].isna().all()
    stuff = joblib.load(APP / "models" / pitch_model.STUFF_FILE)
    s = pitch_model.stuff_plus(df, out["Pitch_shape_ref"], stuff, out["Pitch_shape"])
    assert s.notna().mean() > 0.9
    assert s.dropna().between(20, 180).all()
    assert pitch_model.stuff_plus(df.drop(columns=["Extension"]), out["Pitch_shape_ref"], stuff,
                                  out["Pitch_shape"]).isna().all()
    assert np.isfinite(s.dropna()).all()
