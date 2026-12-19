"""Candidate serving (SERVING.md). The bundles are the scored bytes, every switch defaults off,
the app-side path reproduces the scored held-out candidate predictions, with every switch off each
page of live main (2916c01) renders unchanged apart from listed additions, and each display switch
changes only what SERVING.md says it changes.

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
SWITCHES = (cm.MODEL_SWITCH, cm.COPY_SWITCH, cm.LABEL_SWITCH, cm.BLANK_SWITCH, cm.DISPLAY_SWITCH,
            pitch_model.RULE_III_SWITCH)
LIVE_MAIN = "2916c01"  # the deployed app
ADDED_PAGES = ["Data Diagnostics"]
ADDED_COLUMNS = {"Stuff+ n", "xRV/100", "Pitch_shape_2", "Pitchtype_2", "Pitch_confidence_2", "Pitch_shape_ref",
                 "xRV_100", "Stuff_plus_2", "xRV_100_2"}
TOL = 1e-9
SEED = 20261215
RAW = APP / "data" / "raw" / "usd_baseball_TM_master_file.csv"
needs_portal = pytest.mark.skipif(
    not (PORTAL / "src" / "portal" / "app_model_improve.py").exists() or not IMPROVE.exists(),
    reason="portal checkout with validation/app_model_improve not present (set PORTAL_ROOT)")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _heldout(part: str, source: str) -> pd.DataFrame:
    h = pd.read_csv(IMPROVE / part / "predictions_heldout.csv.gz", float_precision="round_trip", low_memory=False)
    return h[h["source"].eq(source)].reset_index(drop=True)


# ── contract ──────────────────────────────────────────────────────────────────
def test_switches_default_off(monkeypatch):
    for switch in SWITCHES:
        monkeypatch.delenv(switch, raising=False)
        assert not cm.enabled(switch)
        monkeypatch.setenv(switch, "0")
        assert not cm.enabled(switch)
        monkeypatch.setenv(switch, "1")
        assert cm.enabled(switch)
    for value, on in (("", False), ("0", False), ("1", True), (" 1 ", True), ("true", False)):
        monkeypatch.setenv(pitch_model.RULE_III_SWITCH, value)
        assert pitch_model.rule_iii() is on is cm.enabled(pitch_model.RULE_III_SWITCH)


@pytest.mark.parametrize("part", sorted(cm.BUNDLES))
def test_bundle_is_the_scored_candidate(part):
    name, digest, spec = cm.BUNDLES[part]
    bundle = cm.load(part)
    assert bundle["spec"] == spec and bundle["status"] == "development"
    assert [str(f) for f in bundle["estimator"].feature_names_in_] == cm.FEATURES[part]
    if IMPROVE.exists():
        scored = IMPROVE / part / "candidate.joblib"
        assert _sha(scored) == digest == _sha(APP / "models" / name)
        manifest = (IMPROVE / part / "MANIFEST.sha256").read_text(encoding="utf-8")
        assert f"{digest}  candidate.joblib" in manifest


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
        h = _heldout(part, "trackman_usd")
        got = pd.Series(pred.to_numpy(), index=raw["Pitchuid"].astype(str)).reindex(h["unit_id"]).to_numpy()
        assert len(h) > 2000 and np.isfinite(got).all(), part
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


# ── switch off: every live element as main shows it; each switch on: only its own change ─────
def _render(app_dir: Path, data: Path, out: Path, **switches) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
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


def _shows_live(live: tuple, tip: tuple) -> bool:
    """tip shows the live element unchanged: the same element, or the same table with added columns
    only (each live column in the same order, with the same values and the same displayed strings)."""
    if live[0] != tip[0]:
        return False
    if not live[0].endswith("Dataframe"):
        return live[1] == tip[1]
    (a, da), (b, db) = _table(live[1]), _table(tip[1])
    cols = list(a.columns)
    if [c for c in b.columns if c in cols] != cols or not set(b.columns) - set(cols) <= ADDED_COLUMNS:
        return False
    if not (a.index.equals(b.index) and b[cols].equals(a)) or (da is None) != (db is None):
        return False
    return da is None or db[cols].astype(str).equals(da[cols].astype(str))


def _is_addition(page: str, element: tuple) -> bool:
    if page != "Pitch Classification":
        return False
    if element[0].endswith("Markdown"):
        return b"#### Slider and sweeper by batter hand" in element[1]
    return element[0].endswith("Dataframe") and {"Swings", "Whiffs", "Whiff %"} <= set(_table(element[1])[0].columns)


def test_switch_off_shows_every_live_element_as_main(sample_csv, tmp_path):
    """Every switch off: each page of live main 2916c01 renders every element with the same values,
    names and layout; what else shows is an addition listed in SERVING.md (the Data Diagnostics page,
    added table columns, the slider and sweeper table)."""
    app = tmp_path / "app"  # both copies run from the same path: widget ids hash the script path
    _archive(LIVE_MAIN, app)
    want = _render(app, sample_csv, tmp_path / "main.pkl")
    shutil.rmtree(app)
    shutil.copytree(APP, app, ignore=shutil.ignore_patterns(".git", "tests", "__pycache__", ".pytest_cache"))
    got = _render(app, sample_csv, tmp_path / "candidate_off.pkl")
    assert [page for page in got if page not in ADDED_PAGES] == list(want)
    for page in want:
        assert not got[page]["exceptions"] and got[page]["warnings"] == want[page]["warnings"], page
        tip, added = iter(got[page]["elements"]), []
        for live in want[page]["elements"]:
            for element in tip:
                if _shows_live(live, element):
                    break
                added.append(element)
            else:
                pytest.fail(f"{page}: a live {live[0]} is missing or changed")
        added += list(tip)
        assert all(_is_addition(page, element) for element in added), page


def test_diagnostics_names_the_label_rule(rendered_off, monkeypatch):
    monkeypatch.delenv(pitch_model.RULE_III_SWITCH, raising=False)
    off = monitoring.rule_note()
    monkeypatch.setenv(pitch_model.RULE_III_SWITCH, "1")
    assert "argmax" in off and "rule iii" in monitoring.rule_note() and "argmax" not in monitoring.rule_note()
    for page, rendered in rendered_off.items():
        assert (off.encode() in b"".join(d for _, d in rendered["elements"])) == (page == "Data Diagnostics"), page


def _metric_table(rendered: dict) -> pd.DataFrame:
    import pyarrow as pa
    from streamlit.proto.Dataframe_pb2 import Dataframe
    (data,) = [d for n, d in rendered["Pitch Metric AVG Table"]["elements"] if n.endswith("Dataframe")]
    return pa.ipc.open_stream(Dataframe.FromString(data).arrow_data.data).read_all().to_pandas()


def _xwhiff_column(rendered: dict) -> pd.Series:
    return _metric_table(rendered)["xWhiff%"]


@pytest.fixture(scope="module")
def rendered_off(sample_csv, tmp_path_factory):
    return _render(APP, sample_csv, tmp_path_factory.mktemp("off") / "off.pkl")


def test_switch_on_serves_candidates_on_every_page(sample_csv, rendered_off, tmp_path):
    off = rendered_off
    on = _render(APP, sample_csv, tmp_path / "on.pkl", **{cm.MODEL_SWITCH: "1"})
    assert list(on) == list(off)  # every page kept
    for page in on:
        assert not on[page]["exceptions"], page
        assert not [w for w in on[page]["warnings"] if "could not be drawn" in w], page
    a, b = _xwhiff_column(off), _xwhiff_column(on)
    assert b.notna().any() and not np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
    assert on["Ideal Pitch Locations"]["elements"] != off["Ideal Pitch Locations"]["elements"]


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
    for other in off:
        if other != old:
            assert _normalized(copy[other]["elements"]) == _normalized(off[other]["elements"]), other


def test_label_switch_names_stuff_plus_and_credits_the_method(sample_csv, rendered_off, tmp_path):
    off = rendered_off
    label = _render(APP, sample_csv, tmp_path / "label.pkl", **{cm.LABEL_SWITCH: "1"})
    assert list(label) == list(off)  # every page kept, same order
    credited = {"Pitch Metric AVG Table", "Pitch Classification", "Break Plot - Stuff+", "Stuff+ Over Time"}
    for page in off:
        text = b"".join(data for _, data in label[page]["elements"])
        assert not label[page]["exceptions"], page
        assert (cm.STUFF_CREDIT.encode() in text) == (page in credited), page
        assert b"TJStuff+" not in text and b"tj_stuff_plus" not in text, page
        if page not in credited | {"Raw Data"}:
            assert _normalized(label[page]["elements"]) == _normalized(off[page]["elements"]), page
    assert cm.STUFF_NAME in _metric_table(label).columns and "TJStuff+" in _metric_table(off).columns
    raw = lambda r: _table([d for n, d in r["Raw Data"]["elements"] if n.endswith("Dataframe")][0])[0]  # noqa: E731
    assert "Stuff_plus" in raw(label).columns and "tj_stuff_plus" in raw(off).columns


def test_blank_switch_blanks_small_sample_means_only_when_on(sample_csv, rendered_off, tmp_path):
    """The live app shows every Stuff+ and xRV/100 mean; with the small-sample switch a mean over
    fewer than MIN_STUFF_N graded pitches is blanked, and nothing else in the table changes."""
    off = _metric_table(rendered_off)
    blank = _render(APP, sample_csv, tmp_path / "blank.pkl", **{cm.BLANK_SWITCH: "1"})
    on = _metric_table(blank)
    thin = off["Stuff+ n"].between(1, pitch_model.MIN_STUFF_N - 1)
    assert thin.any() and off.loc[thin, ["TJStuff+", "xRV/100"]].notna().all().all()  # live: shown
    assert on.loc[thin, ["TJStuff+", "xRV/100"]].isna().all().all()  # switch on: blanked
    assert on.loc[~thin].equals(off.loc[~thin]) and on["Stuff+ n"].equals(off["Stuff+ n"])
    for page in rendered_off:  # only the two tables that show those means change
        if page not in ("Pitch Metric AVG Table", "Pitch Classification"):
            assert _normalized(blank[page]["elements"]) == _normalized(rendered_off[page]["elements"]), page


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
