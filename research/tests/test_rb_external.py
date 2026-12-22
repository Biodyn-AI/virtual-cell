import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_gross_model_scale_uses_only_donor_clock_pairs():
    from rb_external_gross import early_scale
    assert early_scale([[2, -1], [4, 2]], [[1, -.5], [2, 1]]) == pytest.approx(.5)
    assert early_scale([[1, 2]], [[-1, -2]]) == 0


def test_gross_clock_holdout_excludes_48h_cells(tmp_path):
    from rb_external_gross import specimen_clock
    assert specimen_clock({"1": {"A": "well24"}, "48": {"A": "well48"}}, [1]) == {"well24": (1,"A")}


def test_control_thresholds_separate_two_modes():
    from rb_external_min import cutoffs
    controls = np.r_[np.linspace(-.2,.2,70), np.linspace(3.7,4.1,130)]
    cuts = cutoffs(controls)
    assert set(cuts) == {"otsu", "mixture"}
    for value in cuts.values():
        assert .19 < value < 3.71


def test_percentage_uses_distinct_wells_as_biological_units():
    from rb_external_min import summarize
    measurements = {"1_1": [np.ones(10), np.zeros(10)], "1_2": [np.ones(100)]}
    out = summarize(measurements, .5)
    assert out["mean_well_percent"] == 75
    assert out["cells"] == 120


def test_bounded_cycle_transition_reproduces_both_calibration_clocks():
    from rb_external_inhibitors import states
    on, wash = states(85, 3, 78, [0, 24, 48, 72], 0.)
    assert on[0] == pytest.approx(85)
    assert on[2] == pytest.approx(3)
    assert wash == pytest.approx(78)
    assert np.all(np.diff(on) < 0)
    assert on[1] == pytest.approx(np.sqrt(3 * 85))


def test_density_fraction_preserves_area_and_uses_control_for_cutoff():
    from score_rb_external_miller import fraction_above, control_thresholds
    x = np.linspace(-4, 4, 801)
    lo = np.maximum(1 - abs(x + 2), 0)
    hi = np.maximum(1 - abs(x - 2), 0)
    control = (lo + 3 * hi) / 4
    for threshold in control_thresholds(x, control).values():
        assert fraction_above(x, control, threshold) == pytest.approx(75, abs=.02)
        assert fraction_above(x, .8 * lo + .2 * hi, threshold) == pytest.approx(20, abs=.02)
