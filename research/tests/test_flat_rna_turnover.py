from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_flat_rna_turnover import steepest_excess


def test_fixed_loss_bound_includes_repression_from_an_intermediate_peak():
    # One hour half-life, so pure first-order loss drops one log2 unit per hour.
    assert steepest_excess([0,60,120],[0,-1,-2],60)['excess_log2'] == 0.
    spike = steepest_excess([0,30,60],[0,.7,-.4],60)
    assert spike['interval_minutes'] == [30,60]
    assert spike['excess_log2'] == pytest.approx(.6)
    assert spike['largest_compatible_half_life_min'] == pytest.approx(30/1.1)
    assert steepest_excess([0,30],[None,-.4],60) is None


def test_dilution_contribution_is_removed_before_inferring_native_half_life():
    case = steepest_excess([0,60],[0,-1.5],60,dilution_min=120)
    assert case['excess_log2'] == 0.
    assert case['largest_compatible_half_life_min'] == pytest.approx(60.)
