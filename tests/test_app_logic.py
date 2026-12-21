"""Release-point display, cutter-primary pitchers, Stuff+ minimum n, alternate-label grading,
and the drift monitor and its CLI."""
import json

import numpy as np
import pandas as pd
import pytest

import golden

import candidate_models as cm  # noqa: E402  (golden puts the app on sys.path)

pm = golden.pitch_model
needs_sample = pytest.mark.skipif(not golden.RAW.exists(), reason="TrackMan sample not present")


@pytest.fixture(scope="module", params=["argmax", "rule iii"])
def scored(request):
    """The bundled file classified under each shown-class rule (PITCHER_APP_RULE_III off and on)."""
    df = golden.load_sample()
    clf, stuff = golden.load(pm.CLASSIFIER_FILE), golden.load(pm.STUFF_FILE)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(pm.RULE_III_SWITCH, "1" if request.param == "rule iii" else "0")
        cls = pm.classify(df, clf)
    return df, cls, stuff, request.param


def test_report_release_point_uses_trumedia_relx_convention():
    import pitcher_reports as pr
    # TrackMan RelSide +1.5 ft (RHP, first-base side) is TruMedia RelX -18 in; height 5.75 ft is 69 in
    assert pr.release_in(pd.DataFrame({"Relheight": [5.5, 6.0], "Relside": [1.5, 1.5]})) == {"RelZ": 69.0, "RelX": -18.0}


def _report_rows(monkeypatch, **switches) -> dict:
    """compute_bottom_row_summary on MIN_STUFF_N fastballs and MIN_STUFF_N - 1 sliders."""
    import pitcher_reports as pr
    for switch in (cm.BLANK_SWITCH, cm.DISPLAY_SWITCH):
        monkeypatch.setenv(switch, switches.get(switch, "0"))
    n_big, n_small = pm.MIN_STUFF_N, pm.MIN_STUFF_N - 1
    df = pd.DataFrame({"Pitchtype": ["fastball"] * n_big + ["slider"] * n_small, "Stuff_plus": 105.0,
                       "Delta_run_exp": 0.0, "Strike": True, "Comploc": True, "Swing": False, "Whiff": False,
                       "Inzone": True, "Relspeed": 90.0, "Extension": 6.0, "Horzapprangle": 1.0,
                       "Vertapprangle": -5.0, "Inducedvertbreak": 15.0, "Horzbreak": 8.0, "Relheight": 6.0,
                       "Relside": 2.0}, index=range(n_big + n_small))
    labels, metrics, cells, _ = pr.compute_bottom_row_summary(df)
    return {lab: dict(zip(metrics, c)) for lab, c in zip(labels, cells)}


def test_report_table_hides_stuff_below_min_n_with_the_switches(monkeypatch):
    row = _report_rows(monkeypatch, **{cm.BLANK_SWITCH: "1", cm.DISPLAY_SWITCH: "1"})
    assert row["fastball"]["Stuff+"] == "105.0" and row["slider"]["Stuff+"] == "-"
    assert row["fastball"]["Stuff+ n"] == str(pm.MIN_STUFF_N) and row["slider"]["Stuff+ n"] == str(pm.MIN_STUFF_N - 1)
    assert row["fastball"]["RelX"] == "-24.0" and row["fastball"]["RelZ"] == "72.0"


def test_report_table_shows_every_live_value_with_the_switches_off(monkeypatch):
    """As live main computes them: every Stuff+ mean, release point in feet as TrackMan reports it."""
    row = _report_rows(monkeypatch)
    assert row["fastball"]["Stuff+"] == row["slider"]["Stuff+"] == "105.0"
    assert row["slider"]["Stuff+ n"] == str(pm.MIN_STUFF_N - 1)
    assert row["fastball"]["RelX"] == "2.0" and row["fastball"]["RelZ"] == "6.0"


@needs_sample
def test_cutter_primary_pitcher_gets_no_stuff_plus(scored):
    """Documents today's behavior: Stuff+ takes its fastball reference from the pitcher's most-used
    four-seam or sinker (Pitch_shape_ref). A pitcher whose fastballs are all cutters has no
    reference, so every one of his pitches gets NaN Stuff+; other pitchers are unaffected. The
    Stuff+ reference set never used a cutter as the reference (FF/SI/FA only), so the app does not
    substitute one. No pitcher in the bundled file is cutter-primary: all 8,302 classified pitches
    get Stuff+."""
    df, cls, stuff, _ = scored
    base = pm.stuff_plus(df, cls["Pitch_shape_ref"], stuff, cls["Pitch_shape"])
    assert base.notna().sum() == cls["Pitch_shape"].notna().sum() == 8302
    pid = df["Pitcherid"].value_counts().index[0]
    shape = cls["Pitch_shape_ref"].copy()
    mine = df["Pitcherid"].eq(pid)
    shape[mine & shape.isin(["4S", "SI"])] = "CT"
    s = pm.stuff_plus(df, shape, stuff, cls["Pitch_shape"])
    assert s[mine & shape.notna()].isna().all()
    assert s[~mine].equals(base[~mine])


FAMILY = {"4S": "FB", "SI": "FB", "CT": "CT", "SL": "SL", "SW": "SL", "CB": "CB", "CH": "CH", "FS": "CH"}


@needs_sample
def test_second_label_grading_leaves_top_label_stuff_unchanged(scored):
    df, cls, stuff, rule = scored
    low = cls["Low_confidence"].astype(bool)
    assert low.any() and cls.loc[low, "Pitch_shape_2"].notna().all()
    assert (cls.loc[low, "Pitch_confidence"] < 0.6).all() and not (cls.loc[~low, "Pitch_confidence"] < 0.6).any()
    # the runner-up ranks second on log-probability plus the rule's offset (zero under argmax); under
    # rule iii its probability may be the higher one
    offsets = pm.DECISION_OFFSETS if rule == "rule iii" else dict.fromkeys(pm.DECISION_OFFSETS, 0.0)
    adj = lambda p, s: np.log(p.astype(float)) + s.map(FAMILY).map(offsets)  # noqa: E731
    assert (adj(cls.loc[low, "Pitch_confidence_2"], cls.loc[low, "Pitch_shape_2"])
            <= adj(cls.loc[low, "Pitch_confidence"], cls.loc[low, "Pitch_shape"])).all()
    assert cls.loc[low, "Pitch_shape"].map(FAMILY).eq(cls.loc[low, "Pitch_class"]).all()
    alt = cls["Pitch_shape_2"].where(low)
    s2 = pm.stuff_plus(df, cls["Pitch_shape_ref"], stuff, alt)
    assert s2[low].notna().all() and s2[~low].isna().all()
    # score_shape defaults to shape
    base = pm.stuff_plus(df, cls["Pitch_shape"], stuff)
    assert base.equals(pm.stuff_plus(df, cls["Pitch_shape"], stuff, cls["Pitch_shape"]))
    assert not cls.loc[low, "Pitch_shape_2"].eq(cls.loc[low, "Pitch_shape"]).any()


def test_psi_and_range_share_on_the_reference_sample_itself():
    import monitoring as mon
    x = np.random.default_rng(0).normal(size=5000)
    r = mon.profile(x)
    assert mon.psi(r, x) == pytest.approx(0.0, abs=1e-12)
    assert mon.outside_share(r, x) == pytest.approx(0.02, abs=0.001)
    assert mon.psi(r, x + 1.0) > mon.PSI_ALERT
    assert mon.status(0.3, 0.1, 0.25, 50) == f"n < {mon.MIN_MONITOR_N}"
    assert [mon.status(v, 0.1, 0.25, 500) for v in (0.05, 0.2, 0.3)] == ["ok", "warn", "alert"]


def test_reference_file_holds_aggregates_only():
    import monitoring as mon
    ref = mon.load_reference()
    c = ref["classifier"]
    assert set(c["inputs"]) == set(golden.load(pm.CLASSIFIER_FILE)["features"])
    assert set(ref["stuff"]["inputs"]) == set(golden.load(pm.STUFF_FILE)["features"])
    for rates in (c, c["argmax"]):  # rule iii at the top level, the live argmax rule nested
        assert abs(sum(rates["class_mix"].values()) - 1) < 1e-9 and 0 < rates["low_conf_rate"] < 1
        assert 0 < rates["auto_disagree"] < 1
    assert c["teams"] and c["argmax"]["class_mix"] != c["class_mix"]
    assert all(set(v) == {"n", "quantiles", "edges", "share"} for v in c["inputs"].values())
    cand = ref["candidates"]  # candidate inputs beyond physics, on the Stuff+ scale reference export
    assert list(cand["inputs"]) == sorted(cm.CONTEXT_INPUTS) and cand["n_pitches"] > 20_000
    assert all(set(v) == {"n", "quantiles", "edges", "share", "outside_share"} for v in cand["inputs"].values())
    assert [cand["inputs"][k]["quantiles"]["99"] for k in ("balls", "strikes", "same_side")] == [3, 2, 1]
    assert "PitchUID" not in json.dumps(ref) and len(json.dumps(ref)) < 100_000


@needs_sample
def test_candidate_input_checks_run_only_with_the_candidates():
    """The Candidate input group: two checks per input in CONTEXT_INPUTS, the same thresholds as
    every input check, and absent unless the candidate models are loaded (the model switch)."""
    import monitoring as mon
    df = golden.load_sample()
    models = {"classifier": golden.load(pm.CLASSIFIER_FILE), "stuff": golden.load(pm.STUFF_FILE)}
    ref = mon.load_reference()
    shipped = mon.run_checks(df, models, ref)
    assert not shipped["Group"].eq("Candidate input").any()
    with_candidates = mon.run_checks(df, models | {"whiff_b2": cm.load("whiff"), "rv_b": cm.load("rv")}, ref)
    pd.testing.assert_frame_equal(with_candidates[~with_candidates["Group"].eq("Candidate input")].reset_index(drop=True),
                                  shipped)
    t = with_candidates[with_candidates["Group"].eq("Candidate input")]
    assert len(t) == 2 * len(cm.CONTEXT_INPUTS) and t["Check"].str.startswith("balls (b2, b): ").sum() == 2
    assert t["Check"].str.startswith("PX (b): ").sum() == 2 and t["Status"].isin(["ok", "warn", "alert"]).all()
    x = cm.context_inputs(df)
    for _, row in t.iterrows():
        c = row["Check"].split(" ")[0]
        r, v = ref["candidates"]["inputs"][c], x[c].dropna().to_numpy(float)
        value = mon.psi(r, v) if row["Check"].endswith("PSI") else mon.outside_share(r, v)
        bars = (mon.PSI_WARN, mon.PSI_ALERT) if row["Check"].endswith("PSI") else (mon.RANGE_WARN, mon.RANGE_ALERT)
        assert row["Loaded"] == value and row["Pitches"] == len(v) and row["Status"] == mon.status(value, *bars, len(v))


@needs_sample
def test_cli_exit_codes(tmp_path, monkeypatch):
    from scripts import check_drift
    monkeypatch.setenv(cm.MODEL_SWITCH, "0")  # the shipped checks only (the ship turns the candidates on)
    sample = pd.read_csv(golden.RAW, low_memory=False)
    tor = sample[sample["PitcherTeam"].eq("SAN_TOR")]
    other = sample[~sample["PitcherTeam"].eq("SAN_TOR")]
    (tmp_path / "other.csv").write_text(other.to_csv(index=False))
    assert check_drift.main([str(tmp_path / "other.csv")]) == 1  # batting-practice throwers: unseen team
    (tmp_path / "broken.csv").write_text(tor.drop(columns=["SpinRate"]).head(50).to_csv(index=False))
    assert check_drift.main([str(tmp_path / "broken.csv")]) == 2
    assert check_drift.main([str(tmp_path / "absent.csv")]) == 2
    out = tmp_path / "t.json"
    check_drift.main([str(tmp_path / "other.csv"), "--json", str(out)])
    t = pd.DataFrame(json.loads(out.read_text()))
    team = t[t["Check"].eq("share of pitches from team codes not in training")]
    assert team["Status"].tolist() == ["alert"] and team["Loaded"].tolist() == [1.0]
    assert not t["Group"].eq("Candidate input").any()


@needs_sample
def test_cli_checks_candidate_inputs_with_the_model_switch(tmp_path, monkeypatch):
    from scripts import check_drift
    sample = pd.read_csv(golden.RAW, low_memory=False).head(1000)
    (tmp_path / "s.csv").write_text(sample.to_csv(index=False))
    monkeypatch.setenv(cm.MODEL_SWITCH, "1")
    check_drift.main([str(tmp_path / "s.csv"), "--json", str(tmp_path / "t.json")])
    t = pd.DataFrame(json.loads((tmp_path / "t.json").read_text()))
    assert t["Group"].eq("Candidate input").sum() == 2 * len(cm.CONTEXT_INPUTS)
