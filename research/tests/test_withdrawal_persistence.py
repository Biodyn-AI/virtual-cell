import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_retained_fraction_has_the_correct_initial_and_late_limits():
    from withdrawal_persistence import retention
    assert retention(0, .4) == 1
    assert retention(1, .4) == pytest.approx(.7)
    assert retention(1000, .4) == pytest.approx(.4)
    with pytest.raises(ValueError):
        retention(-1, .4)


def test_fit_uses_common_prior_and_enforces_fraction_bounds():
    from withdrawal_persistence import fit_memory
    # Normal equations. Second gene has no donor evidence and returns to the common fit.
    common, genes = fit_memory(np.array([2., 0, 10., 4.]), np.array([1., 0., -1., 9.]))
    assert common == pytest.approx(9 / 16)
    assert genes[1] == pytest.approx(common)
    assert genes[2] == 0 and genes[3] == 1


def test_nearest_uses_only_donor_relative_clocks_and_ties_average():
    from withdrawal_persistence import nearest_transfer
    donor = {4: {1: {"A":1.}, 3: {"A":3.}}, 8: {4: {"A":4.}}}
    assert nearest_transfer(donor, "A", 10, 5) == pytest.approx(4.)
    assert nearest_transfer({4: donor[4]}, "A", 10, 5) == pytest.approx(2.)
