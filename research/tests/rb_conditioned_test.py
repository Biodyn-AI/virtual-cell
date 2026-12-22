from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_balance_preserves_reference_pool_and_is_bounded():
    from rb_conditioned import equilibrium

    rates = [10.0, 0.9444444, 10.0, 0.0001888889]
    ratio = np.array([0, 0.25, 1.0, 4.0, 1e10])
    h = equilibrium(0.12, 1.05, ratio, rates)
    assert h[0] == pytest.approx(0, abs=1e-11)
    assert h[2] == pytest.approx(0.12, abs=1e-11)
    assert np.all(np.diff(h) > 0)
    assert np.all(h < 1.17 + 1e-12)
    sub = 1.17 - h
    forward = ratio * (sub / (10 + sub)) / (1.05 / 11.05)
    backward = (rates[1] * h / (10 + h) + rates[3] * h) / (
        rates[1] * 0.12 / 10.12 + rates[3] * 0.12
    )
    assert np.allclose(forward[:4], backward[:4])


def test_fixed_state_challenge_never_uses_receiving_pool():
    from rb_conditioned import observer_basis

    setup = {
        "reference": 1.0,
        "donor_state": [0.12, 1.05],
        "kinetics": [10.0, 0.9444444, 10.0, 0.0001888889],
        "scales": {"native_rel": [0, 1, 0.5, 1.2]},
    }
    signal = np.array([0.5, 1.0, 2.0])
    a = observer_basis("direct_plus_fixed_state", signal, 0.12, 1.05, setup)
    b = observer_basis("direct_plus_fixed_state", signal, 0.0005, 0.003, setup)
    assert np.array_equal(a, b)
    assert not np.allclose(
        b, observer_basis("direct_plus_native_rel", signal, 0.0005, 0.003, setup)
    )
