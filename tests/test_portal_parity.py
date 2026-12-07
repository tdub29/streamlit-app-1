"""pitch_model.py hand-copies the portal feature code; check it against the vendored copy
(runs in a clean app checkout) and the vendored copy against a portal checkout when present."""
import inspect
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import pitch_model as pm  # noqa: E402
import portal_reference as ref  # noqa: E402

PORTAL = Path(os.environ.get("PORTAL_ROOT", APP.parent)) / "src" / "portal" / "pitch_classifier.py"


def _pitches(n_pitchers=6, per=40, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pitchers):
        throws = "Left" if p % 3 == 0 else "Right"
        for k in range(per):
            fb, sw = k % 5 == 0, k % 5 == 2
            rows.append({"pitcher": f"P{p}", "throws": throws, "velo": (92 if fb else 82) + rng.normal(),
                         "spin": 2300 + rng.normal(0, 150), "axis": 210.0 + rng.normal(0, 20),
                         "ivb": (16 if fb else 0) + rng.normal(), "hb": (10 if fb else -14 if sw else -4) + rng.normal(),
                         "rel_h": 6.0, "rel_s": 2.0, "ext": 6.2})
    return pd.DataFrame(rows)


def test_feature_list_matches():
    assert set(ref.FEATURES) <= set(pm.add_fastball_diffs(pm.mirror_lhp(_pitches())).columns)


@pytest.mark.parametrize("seed", [0, 3, 11])
def test_features_and_shapes_match_reference(seed):
    raw = _pitches(seed=seed)
    ours, theirs = pm.add_fastball_diffs(pm.mirror_lhp(raw)), ref.add_fastball_diffs(ref.mirror_lhp(raw))
    pd.testing.assert_frame_equal(ours[ref.FEATURES], theirs[ref.FEATURES])
    cls = pd.Series(np.where(ours["velo"] > 88, "FB", "SL"), index=ours.index)
    assert pm.shape_subtype(cls, ours).equals(ref.shape_subtype(cls, theirs))


def test_features_match_reference_on_bundled_file():
    import golden
    if not golden.RAW.exists():
        pytest.skip("TrackMan sample not present")
    df = golden.load_sample()
    raw = pd.DataFrame({k: pd.to_numeric(df[v], errors="coerce") for k, v in pm.TM.items()})
    raw["pitcher"], raw["throws"] = df["Pitcherid"].astype(str), df["Pitcherthrows"]
    raw = raw.dropna()
    raw = raw[raw["velo"].between(50, 105) & (raw["spin"] > 0)]
    assert len(raw) > 8000
    ours, theirs = pm.add_fastball_diffs(pm.mirror_lhp(raw)), ref.add_fastball_diffs(ref.mirror_lhp(raw))
    pd.testing.assert_frame_equal(ours[ref.FEATURES], theirs[ref.FEATURES], check_exact=True)


def test_vendored_copy_matches_portal_checkout():
    if not PORTAL.exists():
        pytest.skip("portal checkout not present")
    import importlib.util
    spec = importlib.util.spec_from_file_location("portal_pitch_classifier", PORTAL)
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    assert pc.FEATURES == ref.FEATURES
    for name in ("mirror_lhp", "add_fastball_diffs", "shape_subtype"):
        assert inspect.getsource(getattr(pc, name)) == inspect.getsource(getattr(ref, name)), name
    assert inspect.getsource(pc).count("SUBTYPE_RULES = {") == 1
    for c, rule in pc.SUBTYPE_RULES.items():
        assert rule[1:] == ref.SUBTYPE_RULES[c][1:], c
