import numpy as np
import torch
import pytest

from scripts.repeat_surface_capture import CaptureEstimator, cell_signals, remeasure, antibody_counts
from scripts.repeat_surface_network import GRID
from scripts.repeat_surface_predict import inputs, forecast, panel_distribution


@pytest.mark.parametrize("head", ["categorical", "mixture"])
def test_remeasurement_and_query_independence(head):
    rng = np.random.default_rng(42)
    historical = rng.poisson(12, size=(256, 27))
    states = cell_signals(historical)
    panel = remeasure(torch.tensor(states)[None])
    secondary = antibody_counts(torch.tensor(states)[None].repeat(3, 1, 1))
    assert secondary.shape == (3, 256, 27)
    assert torch.all(secondary >= 0) and torch.equal(secondary.round(), secondary)
    assert panel.shape == (1, 256, 27)
    assert torch.all(panel >= 0)
    assert torch.equal(panel.round(), panel)
    model = CaptureEstimator(head=head).eval()
    with torch.no_grad():
        other = panel[:, 128:, :20].clone()
        first = model(panel[:, :128], other)
        other[:, 1:] = 300
        second = model(panel[:, :128], other[:, :1])
    assert first.shape == (1, 128, 7, len(GRID) - 1)
    assert first.min() >= 0 and first.max() <= 1
    assert torch.all(torch.diff(first, dim=-1) >= 0)
    torch.testing.assert_close(first[:, :1], second, atol=1e-6, rtol=1e-5)


def test_submission_does_not_consume_extra_observations():
    sample = {'x': np.ones((128, 20)), 'y': np.ones((128, 7)),
              'query': np.ones((2, 20)), 'query_y': np.zeros((2, 7))}
    inputs_before = inputs(sample)
    sample['query_y'][:] = 100
    inputs_after = inputs(sample)
    model = CaptureEstimator().eval()
    np.testing.assert_array_equal(forecast(model, *inputs_before), forecast(model, *inputs_after))
    sample['query'][0, 0] = -1
    with pytest.raises(ValueError):
        inputs(sample)


def test_frozen_recipe_for_public_and_dedicated_predictions():
    dedicated = np.full((2, 7, 64), .5)
    external = [np.full_like(dedicated, v) for v in (.2, .4, .6)]
    np.testing.assert_allclose(panel_distribution(dedicated, external), .48)
    with pytest.raises(ValueError):
        panel_distribution(dedicated, external[:2])
