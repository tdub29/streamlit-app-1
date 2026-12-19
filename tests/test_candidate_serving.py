"""Candidate serving (SERVING.md). The bundles are the scored bytes, every switch defaults off,
the app-side path reproduces the scored held-out candidate predictions, with only the rule iii
switch on every page renders the same elements as review-fixes (f6b2fc5) apart from the Data
Diagnostics line that names the label rule, the copy switch retitles the location page only and the
label switch renames Stuff+ and adds its method credit only.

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
SWITCHES = (cm.MODEL_SWITCH, cm.COPY_SWITCH, cm.LABEL_SWITCH, pitch_model.RULE_III_SWITCH)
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


# ── switch off: same rendered output as review-fixes; switch on: every page renders ─────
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


def test_rule_iii_alone_renders_same_as_review_fixes(sample_csv, tmp_path, monkeypatch):
    # Both copies run from the same path: widget ids hash the script path.
    app = tmp_path / "app"
    archive = subprocess.run(["git", "-C", str(APP), "archive", REVIEW_FIXES], capture_output=True)
    if archive.returncode:
        pytest.skip(f"{REVIEW_FIXES} not available to git archive")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(app, filter="data")
    want = _render(app, sample_csv, tmp_path / "review_fixes.pkl")
    shutil.rmtree(app)
    shutil.copytree(APP, app, ignore=shutil.ignore_patterns(".git", "tests", "__pycache__", ".pytest_cache"))
    got = _render(app, sample_csv, tmp_path / "candidate_rule_iii.pkl", **{pitch_model.RULE_III_SWITCH: "1"})
    monkeypatch.setenv(pitch_model.RULE_III_SWITCH, "1")
    note = monitoring.rule_note().encode()  # review-fixes lacks only this line: Data Diagnostics names the rule
    assert list(got) == list(want)
    for page in want:
        assert not got[page]["exceptions"], page
        assert got[page]["warnings"] == want[page]["warnings"], page
        elements = _normalized(got[page]["elements"])
        assert sum(note in data for _, data in elements) == (page == "Data Diagnostics"), page
        assert [e for e in elements if note not in e[1]] == _normalized(want[page]["elements"]), page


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
        assert pitch_model.STUFF_LABEL.encode() not in text, page
        if page not in credited:
            assert _normalized(label[page]["elements"]) == _normalized(off[page]["elements"]), page
    assert cm.STUFF_NAME in _metric_table(label).columns and pitch_model.STUFF_LABEL in _metric_table(off).columns
