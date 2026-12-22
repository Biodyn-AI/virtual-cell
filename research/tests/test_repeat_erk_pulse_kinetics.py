import numpy as np
import pandas as pd
import pytest

from repeat_erk_pulse_kinetics import (
    individual_amplitude,
    historical_split,
    kinetic_forecasts,
)


def test_historical_amplitude_recovers_cell_gains_and_reverts_for_new_tracks():
    train = pd.DataFrame(
        {"site": ["s"] * 6, "field": ["f"] * 6, "track": [1, 1, 1, 2, 2, 2]}
    )
    activation = np.array([0.3, 0.5, 0.7] * 2)
    errors = activation * np.array([2.0, 2.0, 2.0, -2.0, -2.0, -2.0])
    query = pd.DataFrame({"site": ["s"] * 3, "field": ["f"] * 3, "track": [1, 2, 9]})
    amp, by_site = individual_amplitude(train, activation, errors, query)
    np.testing.assert_allclose(amp, [2.0, -2.0, 0.0], atol=1e-10)
    assert by_site["s"]["paired_cells"] == 2


def test_calibration_validation_is_a_later_event_in_the_same_field():
    f = pd.DataFrame(
        {"field": ["a"] * 6 + ["b"] * 2, "minute": [1, 1, 2, 2, 3, 3, 1, 1]}
    )
    fit, validate = historical_split(f)
    assert set(f.minute[validate]) == {3}
    assert not np.any(fit & validate)


def test_numerical_fit_rejects_receiving_outcomes():
    train = pd.DataFrame({"role": ["calibration"], "response": [0.1]})
    query = pd.DataFrame({"role": ["held"], "response": [1.0]})
    with pytest.raises(ValueError, match="masked"):
        kinetic_forecasts(train, query)
