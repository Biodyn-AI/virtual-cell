import json
from pathlib import Path

import numpy as np
import pytest

from scripts.repeat_surface_confirmation import NOMINEE, order, ordered_loss
from scripts.repeat_surface_confirmation_sensitivity import extra_forecasts, expanded, WEIGHTS
from scripts.repeat_surface_fusion import INPUTS, predict
from scripts.repeat_surface_score import GRID, WIDTHS


def test_supplement_contains_all_remaining_variants_and_replays_original_formula():
    weights = json.loads(WEIGHTS.read_text())
    main = json.loads(Path('results/repeat_surface_transfer_baselines.json').read_text())
    assert len(weights) == 28 and NOMINEE not in weights
    assert set(weights).isdisjoint([*main['methods'], *main['base'], *main['residual']])
    rng = np.random.default_rng(42)
    query = rng.poisson(5, (3, 20))
    cdf = np.sort(rng.random((len(INPUTS), 3, 7, len(WIDTHS)), dtype='f'), axis=-1)
    actual = extra_forecasts(list(INPUTS), cdf, query, weights)
    assert actual.shape == (28, 3, 7, len(WIDTHS)) and actual.dtype == np.float32
    for forecast, coef in zip(actual, weights.values()):
        expected = predict(dict(zip(INPUTS, cdf)), query, coef).astype('f')
        np.testing.assert_array_equal(forecast, expected)


def test_nominee_never_in_rival_pairs_and_order_matches_actual_losses():
    rng = np.random.default_rng(123)
    cdf = np.sort(rng.random((4, 5, 7, len(WIDTHS))), axis=-1)
    names, combined = expanded(['A', 'B', NOMINEE], cdf[:3], ['C'], cdf[3:])
    assert order(names) == ['A', 'B', 'C', 'A+B', 'A+C', 'B+C', NOMINEE]
    y = rng.integers(0, 100, size=(5, 7))
    manual = [cdf[0], cdf[1], cdf[3], (cdf[0]+cdf[1])/2, (cdf[0]+cdf[3])/2,
              (cdf[1]+cdf[3])/2, cdf[2]]
    expected = [(((f - (y[..., None] <= GRID[:-1]))**2) @ WIDTHS).mean() for f in manual]
    np.testing.assert_allclose(ordered_loss(combined, y), expected)
    with pytest.raises(ValueError):
        expanded(['A', 'B', NOMINEE], cdf[:3], ['A'], cdf[3:])
    with pytest.raises(ValueError):
        expanded([NOMINEE, 'A', 'B'], cdf[:3], ['C'], cdf[3:])
