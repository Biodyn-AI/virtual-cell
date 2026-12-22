import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_effective_clock import (
    equivalent_projection,
    fit_curve,
)


def test_known_changing_clock_is_recovered_from_physical_fractions():
    k = np.linspace(0.03, 0.4, 20)
    beta = 1.5
    a = np.exp(-k * 0.5**beta)
    b = np.exp(-k)
    y = np.exp(-k * 4**beta)
    fit = np.arange(20) % 4 != 0
    np.testing.assert_allclose(equivalent_projection(a, b, beta), y)
    selected, pred = fit_curve(a, b, y, fit)
    assert selected == beta
    y[~fit] = 1
    second, other = fit_curve(a, b, y, fit)
    assert second == selected
    np.testing.assert_array_equal(other, pred)
