import numpy as np
import pytest

from scripts.repeat_nci_binary_design import endpoint_null_witness, matched_design_requirement


def test_asymmetric_heterogeneous_null_and_attainable_endpoint_probability():
    low, high = np.array([-.8, -.2]), np.array([.2, .3])
    out = endpoint_null_witness(low, high)
    probabilities = np.array(out["high_probabilities"])
    assert np.sum(low + probabilities * (high-low)) == pytest.approx(0)
    grid = np.linspace(0, 1, 101)
    feasible = [p*q for p in grid for q in grid if sum(low + np.array([p,q])*(high-low)) <= 1e-14]
    assert out["probability_all_high"] >= max(feasible)-1e-12
    assert out["probability_all_high"] == pytest.approx(.5)


def test_same_profile_cell_requirement_uses_strict_positivity():
    # Each cell can have a gain of at most 1/4, with a possible range of width 1.
    # At the chosen alpha, exactly 40 lines give the ideal lower bound zero.
    result = matched_design_requirement(np.full(4, -.75), np.full(4, .25), np.exp(-5))
    assert result == 41
