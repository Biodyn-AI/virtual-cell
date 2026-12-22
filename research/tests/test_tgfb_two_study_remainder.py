from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_correction_uses_the_smallest_reliable_residual_in_both_donors():
    from forecast_tgfb_two_study_remainder import correction
    assert correction([.3,.4,.18], [.2,.9]) == pytest.approx(.09)
    assert correction([-.4,-.22],[-.5,-.7]) == pytest.approx(-.11)
    assert correction([.3,.4],[.2,-.15]) == 0.
    assert correction([.1,.3],[.4,.2]) == 0.
    assert correction([], [.2,.3]) == 0.
