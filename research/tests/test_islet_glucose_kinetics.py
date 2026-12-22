import math

import pytest

from vhcell.islet_glucose_kinetics import (
    glucose_oxygen_demand_ratio,
    local_insulin_production,
    simulate_glucose_step_release,
)


def test_published_half_response_and_rate_dependence():
    fast, slow = local_insulin_production(7.9, 0)
    assert fast == 0
    assert slow == pytest.approx(0.9e-5)
    assert local_insulin_production(5, -2)[0] == 0
    near_maximum = local_insulin_production(5, 1e8)[0]
    assert local_insulin_production(5, 1.35)[0] == pytest.approx(near_maximum / 2)


def test_volume_normalized_steady_rates_and_oxygen():
    basal = local_insulin_production(3, 0)
    assert simulate_glucose_step_release(3, 3, [0, 7, 100000]) == pytest.approx([basal] * 3)
    after = simulate_glucose_step_release(3, 11, [0, 3, 60, 120])
    assert after[1][0] > 0
    assert after[-1][0] < 1e-12
    assert after[-1][1] == pytest.approx(local_insulin_production(11, 0)[1], rel=1e-6)
    assert glucose_oxygen_demand_ratio(2.8, 16.7) == pytest.approx(1.7381423878046487)


def test_sampling_a_trajectory_on_a_finer_grid_preserves_original_values():
    sparse = simulate_glucose_step_release(5.6, 16.7, [0, 3, 9.125, 30])
    dense = simulate_glucose_step_release(5.6, 16.7, [0, 1.125, 3, 5, 9.125, 12, 30])
    for a, b in zip(sparse, [dense[i] for i in [0, 2, 4, 6]], strict=True):
        assert a == pytest.approx(b, rel=1e-10, abs=1e-15)


@pytest.mark.parametrize('bad', [-1, math.nan, math.inf])
def test_invalid_concentrations_and_sampling_times(bad):
    with pytest.raises(ValueError):
        local_insulin_production(bad, 0)
    with pytest.raises(ValueError):
        simulate_glucose_step_release(3, 11, [0, bad])
