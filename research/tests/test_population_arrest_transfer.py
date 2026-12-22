import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_constant_entry_loss_accumulates_after_committed_cells_clear():
    from population_arrest_transfer import exposure
    clock = np.arange(0., 49., .5)
    observed = exposure(clock, np.ones(len(clock)), 8.)
    expected = clock - 8. * (1. - np.exp(-clock / 8.))
    np.testing.assert_allclose(observed, expected, atol=.011)
    np.testing.assert_allclose(exposure(clock, np.ones(len(clock)), 0.), clock)


def test_predictions_ignore_replication_after_observation_budget():
    from population_arrest_transfer import local_methods
    grid = np.arange(73.)
    basis = {'native': grid, 'native_delay': grid, 'delay': grid}
    xs = np.arange(3., 55., 3.)
    ys = -.02 * xs
    before = local_methods(xs, ys, grid, basis, 48.)
    ys[xs > 24] = 10.
    assert local_methods(xs, ys, grid, basis, 48.) == before
    assert abs(before['rate'] + .96) < .0001


def test_time_interpolation_refuses_unobserved_horizons():
    from population_arrest_transfer import bracket
    assert bracket([0, 12], [2., 4.], 6) == 3.
    assert bracket([0, 12], [2., 4.], 13) is None


def test_bounded_growth_link_allows_arrest_and_excludes_negative_net_doublings():
    from cycling_growth_transfer import effective_growth
    assert effective_growth(2.5, 2, 1) == -2.5
    assert effective_growth(4., -1, .9) == 0.
    assert effective_growth(4., .5, .5) == -1.


def test_dose_interpolation_and_early_anchor_yield_a_treated_to_vehicle_ratio():
    from predict_mcf10a_growth import forecast
    per_dose = [[.1, [0.,24.,48.], [0.,-.25,-.75]], [10.,[0.,24.,48.],[0.,-.75,-1.25]]]
    d = {"curves":{"Palbociclib":per_dose}}
    pred = forecast(d, "Palbociclib", 1., 48, 24, 100., 100.)
    assert abs(pred["donor_log2_ratio"] + 1.) < 1.e-10
    assert abs(pred["day_one_adjusted_log2_ratio"] + .5) < 1.e-10
    assert abs(pred["day_one_adjusted_treated_over_vehicle"] - 2**-.5) < 1.e-10
