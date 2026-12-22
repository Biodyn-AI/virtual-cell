import itertools

import numpy as np

from scripts.repeat_citrate_diagnostics import serial_bounds, candidate_panel


def test_serial_bounds_cover_exact_resampling_and_constant_contrasts():
    differences = np.array([[-.1, .2], [.4, .02], [.2, -.06], [0., .1]])
    exact = np.array([
        differences[list(sample)].mean(axis=0).min()
        for sample in itertools.product(range(4), repeat=4)
    ])
    bounds = serial_bounds(differences, .05)
    assert (exact < bounds[0]).mean() <= .025
    assert (exact > bounds[1]).mean() <= .025
    np.testing.assert_allclose(serial_bounds(np.full((6, 8), -.4), .05), [-.4, -.4])


def test_swapping_candidate_keeps_every_rival_and_uses_equal_donors():
    names = ['chosen', 'calibration', 'third']
    errors = np.array([[.4, .1, .2], [.8, .2, .4], [.2, .1, .3]])
    draws = np.array([[2, 1, 0], [1, 1, 1], [1, 0, 2]])
    score = candidate_panel(errors, names, 'calibration', range(3), draws)
    assert score['best_rival'] == 'third'
    assert score['methods'] == 3
    assert score['donors_won'] == 3
    np.testing.assert_allclose(score['gain'], 1 / 6)
