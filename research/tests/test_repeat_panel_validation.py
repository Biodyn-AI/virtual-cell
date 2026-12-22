import numpy as np
import pytest
import torch

from scripts import repeat_panel_validation as validation


def example():
    rng = np.random.default_rng(128)
    x = rng.poisson(5, (128, 7))
    y = rng.poisson(3, (128, 6))
    query = rng.poisson(5, (46, 7))
    local = np.sort(rng.random((128, 6, 64)), axis=-1)
    historical = np.sort(rng.random((128, 6, 64)), axis=-1)
    return x, y, query, local, historical


def test_student_forecasts_have_no_own_block_labels():
    class Constant(torch.nn.Module):
        def forward(self, reference, query):
            # The padded student layout stores paired responses at columns 20 through 25.
            value = reference[:, :, 20:26].mean(1)
            return value[:, None, :, None].expand(-1, query.size(1), -1, 64).sigmoid()

    x, y, q, _, _ = example()
    before = validation.student_folds([Constant()], x, y)
    y[33] = 100
    after = validation.student_folds([Constant()], x, y)
    assert before.shape == (128, 6, 64)
    np.testing.assert_array_equal(before[32:64], after[32:64])
    assert np.all(after[:32] > before[:32])


def test_recover_closed_form_blend_without_shrinkage():
    _, y, _, local, historical = example()
    a, d = validation.coefficients(y, historical, local)
    for j in range(6):
        w = (a[:, j].sum() / d[:, j].sum()).clip(0, 1)
        def loss(u):
            truth = y[:, j, None] <= validation.GRID[:-1]
            return (((u*local[:, j] + (1-u)*historical[:, j] - truth)**2) @ validation.WIDTHS).mean()
        assert loss(w) <= min(loss(t) for t in np.arange(0, 1.001, .01)) + 1e-12


def test_tied_reference_forecasts_use_prior_and_exact_methods_agree():
    x, y, q, local, _ = example()
    weights = validation.weights(x, y, q, local, local)
    assert list(weights) == list(validation.RULES)
    for name, value in weights.items():
        assert value.shape == (46, 6) and np.isfinite(value).all()
        np.testing.assert_allclose(value, .25, rtol=0, atol=1e-11)


def test_one_exact_predictor_moves_all_weights_toward_it():
    x, y, q, local, _ = example()
    truth = (y[..., None] <= validation.GRID[:-1]).astype(float)
    up = validation.weights(x, y, q, local, truth)
    down = validation.weights(x, y, q, truth, local)
    for key in up:
        assert up[key].max() <= 1 and down[key].min() >= 0
        assert np.all(up[key] > .25) and np.all(down[key] < .25)


def test_rows_permute_and_mismatches_fail():
    x, y, q, local, historical = example()
    w = validation.weights(x, y, q, historical, local)
    r = validation.weights(x[::-1], y[::-1], q[::-1], historical[::-1], local[::-1])
    for key in w:
        np.testing.assert_allclose(w[key], r[key][::-1], atol=1e-12)
    with pytest.raises(ValueError):
        validation.weights(x, y, q, historical, local[:100])
