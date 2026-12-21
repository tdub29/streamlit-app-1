"""Candidate serving (SERVING.md). The bundles are the scored bytes; the ship configuration turns on
the model, copy and label switches and nothing else, and setting a variable to 0 turns its switch
off; the app-side path reproduces the scored held-out candidate predictions; with every switch
forced off each page of live main (2916c01) renders unchanged apart from listed additions; and
each switch changes only what SERVING.md says it changes.

The held-out parity tests need the portal checkout (PORTAL_ROOT) with validation/app_model_improve
from the corrected-count re-runs (portal commits 333e707 and 09e0277); they skip without it."""
import hashlib
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import candidate_models as cm  # noqa: E402
import monitoring  # noqa: E402
import pitch_model  # noqa: E402

PORTAL = Path(os.environ.get("PORTAL_ROOT", APP.parent))
IMPROVE = PORTAL / "validation" / "app_model_improve"
REVIEW_FIXES = "f6b2fc5"
SCORED = {"whiff": "b2", "rv": "b"}  # held-out prediction column of each served candidate
HELDOUT_TRACKMAN = {"whiff": 2657, "rv": 6249}  # held-out TrackMan rows of each scored run
SWITCHES = (cm.MODEL_SWITCH, cm.COPY_SWITCH, cm.LABEL_SWITCH, cm.BLANK_SWITCH, cm.DISPLAY_SWITCH,
            pitch_model.RULE_III_SWITCH)
LIVE_MAIN = "2916c01"  # the deployed app
ADDED_PAGES = ["Data Diagnostics"]
ADDED_COLUMNS = {  # per page: the only columns a live table may gain
    "Pitch Metric AVG Table": {"Stuff+ n", "xRV/100"},
    "Pitch Classification": {"Stuff+ n", "xRV/100"},
    "Raw Data": {"Pitch_shape_2", "Pitchtype_2", "Pitch_confidence_2", "Pitch_shape_ref", "xRV_100",
                 "Stuff_plus_2", "xRV_100_2"},
}
STUFF_PAGES = {"Pitch Metric AVG Table": "table", "Pitch Classification": "classification",
               "Break Plot - Stuff+": "colorbar", "Stuff+ Over Time": "table", "Raw Data": "raw"}
TOL = 1e-9
SEED = 20261215
RAW = APP / "data" / "raw" / "usd_baseball_TM_master_file.csv"
needs_portal = pytest.mark.skipif(
    not (PORTAL / "src" / "portal" / "app_model_improve.py").exists() or not IMPROVE.exists(),
    reason="portal checkout with validation/app_model_improve not present (set PORTAL_ROOT)")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_ok(part: str, name: str) -> bool:
    lines = (IMPROVE / part / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    return f"{_sha(IMPROVE / part / name)}  {name}" in lines


def _heldout(part: str, source: str) -> pd.DataFrame:
    h = pd.read_csv(IMPROVE / part / "predictions_heldout.csv.gz", float_precision="round_trip", low_memory=False)
    return h[h["source"].eq(source)].reset_index(drop=True)


# ── contract ──────────────────────────────────────────────────────────────────
def test_ship_configuration(monkeypatch):
    """Unset: the model, copy and label switches are on (the ship) and every other switch is off.
    Set: only "1" (surrounding whitespace ignored) turns a switch on; "0" rolls a shipped one back."""
    assert set(cm.SHIPPED) == {cm.MODEL_SWITCH, cm.COPY_SWITCH, cm.LABEL_SWITCH}
    for switch in SWITCHES:
        monkeypatch.delenv(switch, raising=False)
        assert cm.enabled(switch) is (switch in cm.SHIPPED), switch
        for value, on in (("", False), ("0", False), ("true", False), ("1", True), (" 1 ", True)):
            monkeypatch.setenv(switch, value)
            assert cm.enabled(switch) is on, (switch, value)
    for value, on in ((None, False), ("", False), ("0", False), ("1", True), (" 1 ", True), ("true", False)):
        if value is None:
            monkeypatch.delenv(pitch_model.RULE_III_SWITCH, raising=False)
        else:
            monkeypatch.setenv(pitch_model.RULE_III_SWITCH, value)
        assert pitch_model.rule_iii() is on is cm.enabled(pitch_model.RULE_III_SWITCH)


@pytest.mark.parametrize("part", sorted(cm.BUNDLES))
def test_bundle_contents(part):
    name, digest, spec = cm.BUNDLES[part]
    bundle = cm.load(part)
    assert bundle["spec"] == spec and bundle["status"] == "development" and _sha(APP / "models" / name) == digest
    assert [str(f) for f in bundle["estimator"].feature_names_in_] == cm.FEATURES[part]


@needs_portal
@pytest.mark.parametrize("part", sorted(cm.BUNDLES))
def test_bundle_is_the_scored_file(part):
    name, digest, _ = cm.BUNDLES[part]
    assert _sha(IMPROVE / part / "candidate.joblib") == digest == _sha(APP / "models" / name)
    assert _manifest_ok(part, "candidate.joblib")


def test_load_refuses_changed_bytes(tmp_path, monkeypatch):
    name = cm.BUNDLES["rv"][0]
    (tmp_path / name).write_bytes((APP / "models" / name).read_bytes() + b"\0")
    monkeypatch.setattr(cm, "MODELS", tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        cm.load("rv")


def test_platoon_and_missing_inputs():
    side = cm.platoon(pd.Series(["R", "Right", "L", "Undefined", None, " left"]),
                      pd.Series(["Right", "R", "Right", "Left", "Left", "L"]))
    assert side.tolist()[:3] == [1.0, 1.0, 0.0] and side.iloc[5] == 1.0 and side.iloc[3:5].isna().all()
    bundle = cm.load("rv")
    base = dict(start_speed=90.0, spin_rate=2300.0, extension=6.0, az=15.0, ax=8.0, x0=-24.0, z0=70.0,
                PX=0.0, PZ=2.5, same_side=1.0, balls=1.0, strikes=1.0)
    x = pd.DataFrame([base, {**base, "PX": np.nan}, {**base, "balls": 4.0}, {**base, "strikes": -1.0},
                      {**base, "same_side": np.nan}])
    p = cm.predict(bundle, x)
    assert np.isfinite(p.iloc[0]) and p.iloc[1:].isna().all()


def test_location_surface_is_the_count_mix_average():
    bundle = cm.load("rv")
    physics = dict(start_speed=84.0, spin_rate=2400.0, extension=6.1, az=2.0, ax=-6.0, x0=-22.0, z0=68.0)
    rows = pd.DataFrame({"Balls": [0, 0, 0, 3, 7], "Strikes": [0, 0, 0, 2, 1]})
    mix = cm.count_mix(rows)
    assert mix.to_dict() == {(0.0, 0.0): 0.75, (3.0, 2.0): 0.25}
    px, pz = np.array([-0.5, 0.0, 0.5]), np.array([2.0, 3.0])
    got = cm.location_surface(bundle, physics, mix, px, pz, 0)
    grid = got[["PX", "PZ"]].assign(**physics, same_side=0.0)
    want = sum(w * cm.predict(bundle, grid.assign(balls=b, strikes=s)).to_numpy() for (b, s), w in mix.items())
    np.testing.assert_array_equal(got["run_value"].to_numpy(), want)
    assert cm.count_mix(rows.iloc[4:]).to_dict() == {(0.0, 0.0): 1.0}


def test_drift_thresholds_are_the_stated_ones():
    assert (monitoring.RANGE_WARN, monitoring.RANGE_ALERT) == (0.05, 0.10)
    assert (monitoring.PSI_WARN, monitoring.PSI_ALERT) == (0.10, 0.25)
    assert monitoring.MIN_MONITOR_N == 200


# ── held-out parity: the app-side path against the scored predictions ─────────
@pytest.fixture(scope="module")
def improve():
    if str(PORTAL / "src") not in sys.path:
        sys.path.insert(0, str(PORTAL / "src"))
    from portal import app_model_improve
    return app_model_improve


@needs_portal
def test_trackman_heldout_reproduced_by_app_path(improve, monkeypatch):
    """Every held-out TrackMan row of both candidates, rebuilt from the raw files through the app's
    own classifier, stuff_features and candidate_models code. The scorer ran review-fixes'
    pitch_model.py, whose labels are rule iii's, so the app reproduces it with that switch on."""
    monkeypatch.setenv(pitch_model.RULE_III_SWITCH, "1")
    run = json.loads((IMPROVE / "whiff" / "run.json").read_text(encoding="utf-8"))["input_sha256"]
    assert json.loads((IMPROVE / "rv" / "run.json").read_text(encoding="utf-8"))["input_sha256"].items() >= {
        k: v for k, v in run.items() if "TM_master" in k}.items()
    for f in improve.se.TM_FILES:
        assert _sha(PORTAL / f) == run[f], f
    scored_code = subprocess.run(["git", "-C", str(APP), "show", f"{REVIEW_FIXES}:pitch_model.py"],
                                 capture_output=True, check=True).stdout  # LF; the scorer's checkout may be CRLF
    assert run["pitcher-app/pitch_model.py"] in {hashlib.sha256(b).hexdigest()
                                                 for b in (scored_code, scored_code.replace(b"\n", b"\r\n"))}
    assert _sha(APP / "models" / pitch_model.CLASSIFIER_FILE) == run["pitcher-app/models/pitch_classifier.joblib"]
    # Same input boundary as app_model_improve.trackman_predictors: pinned files, snapshot, dedupe.
    raw = improve.snapshot(improve.read_trackman_inputs(), "Date", improve.TRACKMAN_SNAPSHOT, drop_undated=True)
    raw = raw.drop_duplicates("Pitchuid").reset_index(drop=True)
    cls = pitch_model.classify(raw, joblib.load(APP / "models" / pitch_model.CLASSIFIER_FILE))
    f = pitch_model.stuff_features(raw, cls["Pitch_shape_ref"], cls["Pitch_shape"])
    served = {"whiff": cm.xwhiff(raw, cls["Pitch_shape_ref"], cls["Pitch_shape"], cm.load("whiff")),
              "rv": cm.predict(cm.load("rv"), cm.rv_inputs(raw, f))}
    for part, pred in served.items():
        assert _manifest_ok(part, "predictions_heldout.csv.gz"), part
        h = _heldout(part, "trackman_usd")
        got = pd.Series(pred.to_numpy(), index=raw["Pitchuid"].astype(str)).reindex(h["unit_id"]).to_numpy()
        assert len(h) == HELDOUT_TRACKMAN[part] and np.isfinite(got).all(), part
        assert np.abs(got - h[SCORED[part]].to_numpy()).max() < TOL, part
    # Rule iii off (the default): the fastball reference is unchanged and b2 reads the shown shape only
    # through is_fastball, so b2 moves only where the two rules' shapes disagree on it; b reads no label.
    monkeypatch.setenv(pitch_model.RULE_III_SWITCH, "0")
    cls0 = pitch_model.classify(raw, joblib.load(APP / "models" / pitch_model.CLASSIFIER_FILE))
    assert cls0["Pitch_shape_ref"].equals(cls["Pitch_shape_ref"])
    off = cm.xwhiff(raw, cls0["Pitch_shape_ref"], cls0["Pitch_shape"], cm.load("whiff"))
    fastball = lambda shape: shape.isin(["4S", "SI"])  # noqa: E731
    moved = (off - served["whiff"]).abs().gt(0)
    assert moved.any() and not (moved & fastball(cls0["Pitch_shape"]).eq(fastball(cls["Pitch_shape"]))).any()


@pytest.fixture(scope="module")
def trumedia(improve):
    return improve.trumedia_frame()


@needs_portal
@pytest.mark.parametrize("part", sorted(SCORED))
def test_trumedia_heldout_sample_reproduced_by_served_bundle(improve, trumedia, part):
    """A fixed sample of held-out TruMedia rows (the app never sees TruMedia; this pins the bundle
    copy and candidate_models.predict on the scorer's own TruMedia inputs)."""
    rows = improve.aligned_rows(trumedia, part).set_index("unit_id")
    h = _heldout(part, "trumedia_2025").sample(n=2000, random_state=SEED)
    got = cm.predict(cm.load(part), rows.loc[h["unit_id"], cm.FEATURES[part]]).to_numpy()
    assert np.isfinite(got).all()
    assert np.abs(got - h[SCORED[part]].to_numpy()).max() < TOL


# ── rendered pages: forced off as main; the ship; each switch alone ─────────────
def _render(app_dir: Path, data: Path, out: Path, ship: bool = False, **switches) -> dict:
    """Render every page. Each switch not given is forced off ("0"); with ship=True the switches not
    given stay unset, so the committed ship configuration decides them."""
    env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    if not ship:
        env.update(dict.fromkeys(SWITCHES, "0"))
    env.update(switches)
    subprocess.run([sys.executable, "-B", str(APP / "tests" / "apptest_dump.py"), str(app_dir), str(data), str(out)],
                   env=env, check=True, cwd=out.parent, capture_output=True)
    with open(out, "rb") as fh:
        return pickle.load(fh)


def _normalized(elements: list) -> list:
    """Each element's serialized proto, with the random pandas Styler uuid of a styled table
    blanked (the only part of a rendered page that differs between two runs of the same code)."""
    from streamlit.proto.Dataframe_pb2 import Dataframe
    out = []
    for name, data in elements:
        if name.endswith("Dataframe"):
            uuid = Dataframe.FromString(data).arrow_data.styler.uuid.encode()
            data = data.replace(uuid, b"_" * len(uuid)) if uuid else data
        out.append((name, data))
    return out


def _is_image(element: tuple) -> bool:
    return element[0].endswith("ImageList")


def _is_table(element: tuple) -> bool:
    return element[0].endswith("Dataframe")


@pytest.fixture(scope="module")
def sample_csv(tmp_path_factory):
    if not RAW.exists():
        pytest.skip("TrackMan sample not present")
    df = pd.read_csv(RAW, low_memory=False)
    keep = df["Pitcher"].dropna().unique()[:2]
    path = tmp_path_factory.mktemp("data") / "tm.csv"
    df[df["Pitcher"].isin(keep)].head(600).to_csv(path, index=False)
    return path


def _archive(rev: str, dest: Path) -> None:
    archive = subprocess.run(["git", "-C", str(APP), "archive", rev], capture_output=True)
    if archive.returncode:
        pytest.skip(f"{rev} not available to git archive")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(dest, filter="data")


def _table(data: bytes) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """A rendered table's values and, when styled, its displayed strings."""
    import pyarrow as pa
    from streamlit.proto.Dataframe_pb2 import Dataframe
    arrow = Dataframe.FromString(data).arrow_data
    read = lambda b: pa.ipc.open_stream(b).read_all().to_pandas()  # noqa: E731
    return read(arrow.data), (read(arrow.styler.display_values) if arrow.styler.display_values else None)


def _tables(page: dict) -> list:
    return [_table(d) for n, d in page["elements"] if n.endswith("Dataframe")]


def _settings(data: bytes) -> bytes:
    """A table's proto without its data and Styler (compared separately): width, height, config."""
    from streamlit.proto.Dataframe_pb2 import Dataframe
    p = Dataframe.FromString(data)
    p.ClearField("arrow_data")
    return p.SerializeToString(deterministic=True)


def _shows_live(page: str, live: tuple, tip: tuple) -> bool:
    """tip shows the live element unchanged: the same element, or the same table (same settings) with
    only this page's added columns (each live column in the same order, with the same values and the
    same displayed strings)."""
    if live[0] != tip[0]:
        return False
    if not _is_table(live):
        return live[1] == tip[1]
    (a, da), (b, db) = _table(live[1]), _table(tip[1])
    cols = list(a.columns)
    if [c for c in b.columns if c in cols] != cols or not set(b.columns) - set(cols) <= ADDED_COLUMNS.get(page, set()):
        return False
    if _settings(live[1]) != _settings(tip[1]) or not (a.index.equals(b.index) and b[cols].equals(a)):
        return False
    if (da is None) != (db is None):
        return False
    return da is None or db[cols].astype(str).equals(da[cols].astype(str))


def _is_addition(page: str, element: tuple) -> bool:
    if page != "Pitch Classification":
        return False
    if element[0].endswith("Markdown"):
        return b"#### Slider and sweeper by batter hand" in element[1]
    return _is_table(element) and {"Swings", "Whiffs", "Whiff %"} <= set(_table(element[1])[0].columns)


def _sidebar_shows_live(live: list, tip: list) -> bool:
    """The live sidebar, the navigation listing the added pages after the live ones."""
    from streamlit.proto.Radio_pb2 import Radio
    if [n for n, _ in live] != [n for n, _ in tip]:
        return False
    for (name, a), (_, b) in zip(live, tip):
        if name.endswith("Radio"):
            ra, rb = Radio.FromString(a), Radio.FromString(b)
            if (ra.label, ra.default) != (rb.label, rb.default) or list(rb.options) != list(ra.options) + ADDED_PAGES:
                return False
        elif a != b:
            return False
    return True


def test_switch_off_shows_every_live_element_as_main(sample_csv, tmp_path):
    """Every switch forced off: each page of live main 2916c01 renders every element with the same
    values, names, settings and layout, and the same sidebar; what else shows is an addition listed in
    SERVING.md (the Data Diagnostics page, each page's added table columns, the slider and sweeper
    table)."""
    app = tmp_path / "app"  # both copies run from the same path: widget ids hash the script path
    _archive(LIVE_MAIN, app)
    want = _render(app, sample_csv, tmp_path / "main.pkl")
    shutil.rmtree(app)
    shutil.copytree(APP, app, ignore=shutil.ignore_patterns(".git", "tests", "__pycache__", ".pytest_cache"))
    got = _render(app, sample_csv, tmp_path / "candidate_off.pkl")
    assert [page for page in got if page not in ADDED_PAGES] == list(want)
    for page in want:
        assert not got[page]["exceptions"] and got[page]["warnings"] == want[page]["warnings"], page
        assert _sidebar_shows_live(want[page]["sidebar"], got[page]["sidebar"]), page
        assert got[page]["figures"] == want[page]["figures"], page
        tip, added = iter(got[page]["elements"]), []
        for live in want[page]["elements"]:
            for element in tip:
                if _shows_live(page, live, element):
                    break
                added.append(element)
            else:
                pytest.fail(f"{page}: a live {live[0]} is missing or changed")
        added += list(tip)
        assert all(_is_addition(page, element) for element in added), page


@pytest.fixture(scope="module")
def rendered_off(sample_csv, tmp_path_factory):
    return _render(APP, sample_csv, tmp_path_factory.mktemp("off") / "off.pkl")


def test_shipped_state_is_the_three_switches(sample_csv, rendered_off, tmp_path):
    """No switch variable set: the committed ship configuration serves exactly what the model, copy
    and label switches serve together, which is not the forced-off app."""
    ship = _render(APP, sample_csv, tmp_path / "ship.pkl", ship=True)
    three = _render(APP, sample_csv, tmp_path / "three.pkl",
                    **{cm.MODEL_SWITCH: "1", cm.COPY_SWITCH: "1", cm.LABEL_SWITCH: "1"})
    assert list(ship) == list(three) and cm.LOCATION_TITLE in ship and "Ideal Pitch Locations" not in ship
    for page in ship:
        assert not ship[page]["exceptions"], page
        assert _normalized(ship[page]["elements"]) == _normalized(three[page]["elements"]), page
        assert ship[page]["figures"] == three[page]["figures"], page
    assert not _xwhiff_column(ship).equals(_xwhiff_column(rendered_off))


def test_diagnostics_names_the_label_rule(rendered_off, monkeypatch):
    monkeypatch.delenv(pitch_model.RULE_III_SWITCH, raising=False)
    off = monitoring.rule_note()
    monkeypatch.setenv(pitch_model.RULE_III_SWITCH, "1")
    assert "argmax" in off and "rule iii" in monitoring.rule_note() and "argmax" not in monitoring.rule_note()
    for page, rendered in rendered_off.items():
        assert (off.encode() in b"".join(d for _, d in rendered["elements"])) == (page == "Data Diagnostics"), page


def _metric_table(rendered: dict) -> pd.DataFrame:
    return _tables(rendered["Pitch Metric AVG Table"])[0][0]


def _xwhiff_column(rendered: dict) -> pd.Series:
    return _metric_table(rendered)["xWhiff%"]


def test_model_switch_serves_both_candidates(sample_csv, rendered_off, tmp_path):
    off = rendered_off
    on = _render(APP, sample_csv, tmp_path / "on.pkl", **{cm.MODEL_SWITCH: "1"})
    assert list(on) == list(off)  # every page kept
    for page in on:
        assert not on[page]["exceptions"], page
        assert not [w for w in on[page]["warnings"] if "could not be drawn" in w], page
    a, b = _xwhiff_column(off), _xwhiff_column(on)
    assert b.notna().any() and not np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
    # The location page draws the b surface, not the "No data available" fallback: one figure, both
    # panels over the full PX x PZ grid, every other element as with the switch off.
    loc_on, loc_off = on["Ideal Pitch Locations"], off["Ideal Pitch Locations"]
    grid = len(np.arange(-2, 2 + 0.05, 0.05)) * len(np.arange(0.5, 4.5 + 0.05, 0.05))
    assert b"No data available" not in b"".join(d for _, d in loc_on["elements"])
    assert sum(map(_is_image, loc_on["elements"])) == 1 and loc_on["figures"][0]["points"].count(grid) == 2
    assert loc_on["figures"][0]["points"] == loc_off["figures"][0]["points"]
    assert [e for e in loc_on["elements"] if _is_image(e)] != [e for e in loc_off["elements"] if _is_image(e)]
    assert [e for e in _normalized(loc_on["elements"]) if not _is_image(e)] == \
        [e for e in _normalized(loc_off["elements"]) if not _is_image(e)]


@pytest.fixture(scope="module")
def unscorable_csv(sample_csv, tmp_path_factory):
    """The sample with every count of its alphabetically first pitcher made invalid (4 balls), so b2
    cannot score any of his pitches."""
    df = pd.read_csv(sample_csv, low_memory=False)
    df.loc[df["Pitcher"].eq(df["Pitcher"].dropna().min()), "Balls"] = 4
    path = tmp_path_factory.mktemp("unscorable") / "tm.csv"
    df.to_csv(path, index=False)
    return path


def test_model_switch_keeps_every_live_xwhiff_value(unscorable_csv, tmp_path):
    """Per pitch, b2 where it can score and the shipped xWhiff elsewhere: no pitch type loses the
    value the live app shows, and none shows 0.0 for "no prediction"."""
    off = _render(APP, unscorable_csv, tmp_path / "off.pkl")
    on = _render(APP, unscorable_csv, tmp_path / "on.pkl", **{cm.MODEL_SWITCH: "1"})
    a, b = _metric_table(off), _metric_table(on)
    assert a.index.equals(b.index)
    shown = a["xWhiff%"].ne(0)  # live: 0.0 means no prediction on any pitch of the type
    assert b.loc[shown, "xWhiff%"].notna().all() and not b["xWhiff%"].eq(0).any()
    name = min(a.index.get_level_values(0))  # the pitcher b2 cannot score
    mine = a.index.get_level_values(0) == name
    assert (b.loc[mine & shown, "xWhiff%"] == a.loc[mine & shown, "xWhiff%"]).all()  # the shipped values
    assert not np.allclose(a.loc[~mine & shown, "xWhiff%"], b.loc[~mine & shown, "xWhiff%"])  # b2 elsewhere
    (raw_a, _), (raw_b, _) = _tables(off["Raw Data"])[0], _tables(on["Raw Data"])[0]
    live, his = raw_a["xWhiff"].notna(), raw_a["Pitcher"].eq(name)
    assert raw_b.loc[live, "xWhiff"].notna().all()  # no pitch loses its live value
    assert raw_b.loc[his, "xWhiff"].equals(raw_a.loc[his, "xWhiff"]) and live[his].any()


def test_copy_switch_retitles_the_location_page_only(sample_csv, rendered_off, tmp_path):
    off = rendered_off
    copy = _render(APP, sample_csv, tmp_path / "copy.pkl", **{cm.COPY_SWITCH: "1"})
    old = "Ideal Pitch Locations"
    assert list(copy) == [cm.LOCATION_TITLE if page == old else page for page in off]
    page = copy[cm.LOCATION_TITLE]
    assert not page["exceptions"] and cm.LOCATION_TITLE in page["titles"] and old not in page["titles"]
    text = b"".join(data for _, data in page["elements"])
    assert cm.LOCATION_CAPTION.encode() in text and f"## {cm.LOCATION_TITLE}".encode() in text
    copy_words = (old.encode(), cm.LOCATION_TITLE.encode(), cm.LOCATION_CAPTION.encode())
    rest = lambda els: [e for e in _normalized(els) if not any(w in e[1] for w in copy_words)]  # noqa: E731
    assert rest(page["elements"]) == rest(off[old]["elements"]) and len(rest(off[old]["elements"])) >= 3
    assert page["figures"] == off[old]["figures"]
    for other in off:
        if other != old:
            assert _normalized(copy[other]["elements"]) == _normalized(off[other]["elements"]), other


def _renamed(table: pd.DataFrame, names: dict) -> pd.DataFrame:
    return table.rename(columns=names)


def test_label_switch_renames_every_live_name_and_credits_the_method(sample_csv, rendered_off, tmp_path):
    """Each live name (tables, figure titles, axes, colorbar, Raw Data) reads "Stuff+" with the switch
    on; values, displayed strings and every other element stay as with it off; the credit shows on the
    four Stuff+ pages only."""
    off = rendered_off
    label = _render(APP, sample_csv, tmp_path / "label.pkl", **{cm.LABEL_SWITCH: "1"})
    assert list(label) == list(off)  # every page kept, same order
    live_to_on = {v: "Stuff_plus" if k == "raw" else cm.STUFF_NAME for k, v in cm.LIVE_STUFF_NAMES.items()}
    credited = {"Pitch Metric AVG Table", "Pitch Classification", "Break Plot - Stuff+", "Stuff+ Over Time"}
    for page in off:
        a, b = off[page], label[page]
        assert not b["exceptions"], page
        # figures: the same texts with the live names replaced, the same drawn points
        fix = lambda t: t.replace("TJ Stuff+", cm.STUFF_NAME).replace("TJStuff+", cm.STUFF_NAME)  # noqa: E731
        assert [f["points"] for f in b["figures"]] == [f["points"] for f in a["figures"]], page
        assert [f["texts"] for f in b["figures"]] == [[fix(t) for t in f["texts"]] for f in a["figures"]], page
        # tables: the same values and displayed strings under the renamed columns
        for (ta, da), (tb, db) in zip(_tables(a), _tables(b), strict=True):
            names = {c: live_to_on[c] for c in ta.columns if c in live_to_on and page in STUFF_PAGES}
            assert _renamed(ta, names).equals(tb), page
            assert (da is None) == (db is None) and (da is None or _renamed(da, names).astype(str).equals(db.astype(str)))
        # every other element unchanged; the credit is the one addition, on the four pages
        rest = lambda els: [e for e in _normalized(els) if not (_is_table(e) or _is_image(e))]  # noqa: E731
        credit = [e for e in rest(b["elements"]) if cm.STUFF_CREDIT.encode() in e[1]]
        assert len(credit) == (page in credited), page
        assert [e for e in rest(b["elements"]) if e not in credit] == rest(a["elements"]), page
        if page not in STUFF_PAGES:
            assert _normalized(b["elements"]) == _normalized(a["elements"]), page
        # the live name for this page is shown off and gone on
        if page in STUFF_PAGES:
            name = cm.LIVE_STUFF_NAMES[STUFF_PAGES[page]]
            seen = lambda r: name in " ".join([*(t for f in r["figures"] for t in f["texts"]),  # noqa: E731
                                               *(str(c) for t, _ in _tables(r) for c in t.columns)])
            assert seen(a) and not seen(b), page


def test_blank_switch_blanks_small_sample_means_only_when_on(sample_csv, rendered_off, tmp_path):
    """The live app shows every Stuff+ and xRV/100 mean; with the small-sample switch each mean over
    fewer than MIN_STUFF_N graded pitches is blank in the Pitch Metric AVG Table and the Pitch
    Classification summary and slider and sweeper tables, and nothing else changes."""
    blank = _render(APP, sample_csv, tmp_path / "blank.pkl", **{cm.BLANK_SWITCH: "1"})
    means = {"TJStuff+", "Stuff_plus", "xRV/100"}
    checked = 0
    for page in rendered_off:
        a, b = rendered_off[page], blank[page]
        if page not in ("Pitch Metric AVG Table", "Pitch Classification"):
            assert _normalized(b["elements"]) == _normalized(a["elements"]), page
            continue
        rest = lambda els: [e for e in _normalized(els) if not _is_table(e)]  # noqa: E731
        assert rest(b["elements"]) == rest(a["elements"]) and b["figures"] == a["figures"], page
        for (ta, da), (tb, db) in zip(_tables(a), _tables(b), strict=True):
            cols = [c for c in ta.columns if c in means]
            if "Stuff+ n" not in ta.columns:
                assert tb.equals(ta), page  # the flagged table shows no means
                continue
            thin = ta["Stuff+ n"] < pitch_model.MIN_STUFF_N
            assert ta.loc[ta["Stuff+ n"].between(1, pitch_model.MIN_STUFF_N - 1), cols].notna().all().all(), page
            assert tb.loc[thin, cols].isna().all().all(), page
            assert tb.loc[~thin].equals(ta.loc[~thin]) and tb.drop(columns=cols).equals(ta.drop(columns=cols)), page
            if da is not None:
                keep = (~thin).to_numpy()
                assert db[keep].astype(str).equals(da[keep].astype(str)), page
            checked += int(thin.any())
    assert checked >= 2  # small-sample rows exist in the metric and the classification tables


def test_review_display_switch_changes_its_layouts_only(sample_csv, rendered_off, tmp_path):
    review = _render(APP, sample_csv, tmp_path / "review.pkl", **{cm.DISPLAY_SWITCH: "1"})
    assert list(review) == list(rendered_off)
    changed = {"Pitch Classification", "Stuff+ Over Time"}
    for page in rendered_off:
        assert not review[page]["exceptions"], page
        same = _normalized(review[page]["elements"]) == _normalized(rendered_off[page]["elements"])
        assert same != (page in changed), page
    text = b"".join(d for _, d in review["Pitch Classification"]["elements"])
    assert b"also graded as the second type" in text and b"Second type" in text
