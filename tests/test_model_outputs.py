"""Every model output the app shows on the bundled TrackMan file, audited against the 2916c01
fixture (tests/fixtures/model_outputs.csv.gz). With the rule iii switch off (the default) every
output equals 2916c01's. With it on (PITCHER_APP_RULE_III=1) the only change is the decision rule:
the shown class is the highest log-probability plus a per-class offset. So the classifier's
probabilities equal 2916c01's (tests/fixtures/classifier_proba_2916c01.csv.gz), the labels are that
rule applied to them. Stuff+ and xWhiff take the fastball reference from the shapes of the
highest-probability class, which are 2916c01's shapes, so a value moves only on a pitch whose shown
shape changed. The run-value model does not read the label."""
import numpy as np
import pandas as pd
import pytest

import golden

pm = golden.pitch_model
PROBA = golden.APP / "tests" / "fixtures" / "classifier_proba_2916c01.csv.gz"
OFFSETS = {"FB": 0.0, "CT": 0.5, "SL": -0.5, "CB": 0.25, "CH": 0.5}
pytestmark = pytest.mark.skipif(not golden.RAW.exists(), reason="TrackMan sample not present")


def same(a, b):
    """Elementwise equal, with missing on both sides counting as equal (plain bool result)."""
    a, b = a.astype(object), b.astype(object)
    return ((a == b) | (a.isna() & b.isna())).astype(bool)


def test_switch_off_outputs_equal_2916c01(monkeypatch):
    monkeypatch.delenv(pm.RULE_III_SWITCH, raising=False)
    want = pd.read_csv(golden.FIXTURE, float_precision="round_trip")
    got = golden.score().reset_index(drop=True)
    assert got["PitchUID"].tolist() == want["PitchUID"].tolist() and len(want) == 8523
    for c in want.columns:
        assert same(got[c], want[c]).all(), c
    assert same(got["Pitch_shape_ref"], want["Pitch_shape"]).all()


def test_rule_iii_changes_since_2916c01_are_the_decision_rule(monkeypatch):
    monkeypatch.setenv(pm.RULE_III_SWITCH, "1")
    want = pd.read_csv(golden.FIXTURE, float_precision="round_trip")
    p0 = pd.read_csv(PROBA, float_precision="round_trip")
    df = golden.load_sample()
    assert want["PitchUID"].tolist() == p0["PitchUID"].tolist() == df["Pitchuid"].tolist()
    clf = golden.load(pm.CLASSIFIER_FILE)
    classes = np.array(clf["classes"])
    f = pm.classifier_frame(df, clf["features"])
    assert len(f) == p0["p_FB"].notna().sum() == want["Pitch_confidence"].notna().sum() == 8302
    P = p0.loc[f.index, [f"p_{c}" for c in classes]].to_numpy()

    # probabilities identical to 2916c01, whose labels and confidences were their argmax and max
    assert np.array_equal(clf["model"].predict_proba(f[clf["features"]].to_numpy()), P)
    assert (want.loc[f.index, "Pitch_class"].to_numpy() == classes[P.argmax(1)]).all()
    assert np.array_equal(want.loc[f.index, "Pitch_confidence"].to_numpy(float), P.max(1))

    # labels: the offset rule on those probabilities; confidence and flag: the shown class's probability
    got = golden.score().reset_index(drop=True)
    assert len(got) == len(want) == 8523
    top = (np.log(np.clip(P, 1e-12, 1)) + np.array([OFFSETS[c] for c in classes])).argmax(1)
    shown = P[np.arange(len(P)), top]
    assert (got.loc[f.index, "Pitch_class"].to_numpy() == classes[top]).all()
    assert np.array_equal(got.loc[f.index, "Pitch_confidence"].to_numpy(float), shown)
    assert (got.loc[f.index, "Low_confidence"].to_numpy(bool) == (shown < clf["low_conf"])).all()
    moved = got["Pitch_class"].ne(want["Pitch_class"]) & got["Pitch_class"].notna()
    assert moved.any() and got.loc[moved, "Low_confidence"].astype(bool).all()  # a moved label is under 0.5
    unscored = ~got.index.isin(f.index)
    assert got.loc[unscored, "Pitchtype"].eq("unclassified").all()
    assert want.loc[unscored, "Pitch_class"].isna().all()

    # Stuff+ and xWhiff: the fastball reference is 2916c01's, so they move only with the shown shape
    assert same(got["Pitch_shape_ref"], want["Pitch_shape"]).all()
    refs = ["speed_diff", "az_diff", "ax_diff"]
    old = pm.stuff_features(df, want["Pitch_shape"])
    new = pm.stuff_features(df, got["Pitch_shape_ref"], got["Pitch_shape"])
    assert same(old[refs], new[refs]).all().all()
    shape_moved = ~same(got["Pitch_shape"], want["Pitch_shape"])
    for c in ("tj_stuff_plus", "xWhiff"):
        changed = ~same(got[c], want[c])
        assert changed.any() and not (changed & ~shape_moved).any(), c
    assert same(got["rv_plateloc"], want["rv_plateloc"]).all()
