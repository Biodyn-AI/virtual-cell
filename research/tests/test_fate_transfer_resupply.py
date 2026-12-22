from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_dashed_outline_reads_center_and_interpolates_gaps_without_future_labels():
    from fate_transfer_resupply import dashed_center

    path = "M 0 3 L 2 3 L 2 5 L 0 5 Z M 4 7 L 6 7 L 6 9 L 4 9 Z M 8 hidden L 9 hidden L 8 hidden Z"
    assert dashed_center(path, 1) == pytest.approx(4)
    assert dashed_center(path, 3) == pytest.approx(6)
    with pytest.raises(ValueError):
        dashed_center(path, -1)


def test_lagged_and_weighted_rules_use_growth_after_lag_only():
    from fate_transfer_resupply import growth_factors

    reference = lambda t: 2**(t/20)
    outcomes = growth_factors(reference, 12, np.array([.6,.3,.1]))
    assert outcomes["S_G2_M_delay"] == 1
    assert outcomes["instant"] == reference(12)
    assert outcomes["state_mixture"] == pytest.approx(.6 + .3*reference(.195) + .1*reference(12))
