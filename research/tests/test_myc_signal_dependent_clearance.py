import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_myc_signal_dependent_clearance import effective_production, integrate_clearance


def test_recovers_native_trajectory_when_erk_has_no_effect():
    clocks = [0, 17, 58, 130]
    observed = [1, .95, .72, .85]
    production = effective_production(clocks, observed, 10)
    curves = integrate_clearance(clocks, [1, 1.3, .6, 1.8], production, 10, 0)
    assert curves == pytest.approx(observed, abs=1e-9)


def test_constant_kinase_and_production_have_known_equilibrium():
    # A half-sized kinase signal doubles clearance at unit elasticity.
    curves = integrate_clearance([0, 10, 20], [.5]*3, [1, 1], 20, 1)
    assert curves == pytest.approx([1, .75, .625], abs=1e-9)
    assert effective_production([0, 20], [1, 1.5], 20) == pytest.approx([2])


@pytest.mark.parametrize('clocks,signal', [([0, 0], [1, 1]), ([0, 30], [1, 0]), ([0, 10, 20], [1, 1])])
def test_rejects_unsupported_clocks_and_signals(clocks, signal):
    with pytest.raises(ValueError):
        integrate_clearance(clocks, signal, [1]*(len(clocks)-1), 20, 1)


def test_zero_production_gives_exponential_decay():
    trajectory = integrate_clearance([0, 37], [1, 1], [0], 20, 1)
    assert trajectory[-1] == pytest.approx(math.exp(-math.log(2)*37/20), abs=1e-10)
