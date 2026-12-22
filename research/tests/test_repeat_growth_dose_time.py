import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_growth_dose_time import extrapolate, fit_early, suppress


def test_constant_vehicle_growth_and_linear_effect_is_exact():
    dose = np.array([0.01, 0.1, 1.0, 10.0])
    e24 = np.array([0.0, 0.1, 0.4, 0.8])
    e48 = 2 * e24
    assert np.isclose(extrapolate(dose, e48, 0.5, 1, 0), 0.5 - e24).all()
    rho, shift = fit_early(dose, e24, e48)
    assert (rho, shift) == (1.0, 0.0)


def test_dose_time_translation_interpolates_in_log_concentration_and_saturates():
    np.testing.assert_allclose(
        suppress(
            np.array([1.0, 10.0, 100.0]),
            np.array([0.1, 0.5, 0.9]),
            np.array([0.1, 10**0.5, 1000.0]),
        ),
        [0.1, 0.3, 0.9],
    )


def test_shift_model_is_invariant_to_concentration_units():
    dose = np.array([0.03, 0.3, 3.0, 30.0])
    effects = np.array([0.01, 0.2, 0.3, 0.8])
    prediction = extrapolate(dose, effects, 0.2, 1.5, 0.75)
    np.testing.assert_allclose(
        prediction, extrapolate(1000 * dose, effects, 0.2, 1.5, 0.75)
    )
