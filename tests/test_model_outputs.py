"""Every model output the app shows on the bundled TrackMan file equals the 2916c01 fixture."""
import pandas as pd
import pytest

import golden

pytestmark = pytest.mark.skipif(not golden.RAW.exists(), reason="TrackMan sample not present")


def test_outputs_identical_to_fixture():
    want = pd.read_csv(golden.FIXTURE, float_precision="round_trip")
    got = golden.score().reset_index(drop=True)
    assert len(got) == len(want) == 8523
    pd.testing.assert_frame_equal(got[want.columns], want, check_dtype=False, check_exact=True)
