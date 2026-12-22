import numpy as np
import pytest
import torch

from scripts.repeat_viability_transfer import base_grid, Correction, learn, references


def sample():
    return np.array([[[100., 80., 90.], [70., 60., 55.]],
                     [[130., 110., 50.], [99., 100., 98.]],
                     [[20., 0., -5.], [70., 30., 10.]]])


def test_product_controls_and_bounds():
    x = sample()
    raw = references(x)
    np.testing.assert_array_equal(raw['product'][0, 1], [.8*70, 48, 44])
    assert raw['product'][1, 0, 1] == 130 and raw['product'][2, 2, 0] == -3.5
    np.testing.assert_allclose(raw['isotonic'][0, 1], [.85*70, 51, 46.75])
    np.testing.assert_array_equal(raw['isotonic'][1, 0], [99.5, 99.5, 98])
    assert raw['isotonic'][2, 2, 0] == 0
    assert raw['addition'].min() >= 0 and raw['addition'].max() <= 100


def test_independent_reference_matches_zero_update_in_both_orientations():
    tensor = torch.as_tensor(sample(), dtype=torch.float64)/100
    for mode in ('product', 'isotonic', 'constant'):
        initial = Correction().double()
        estimate = initial(tensor, mode).detach().numpy()
        expected = 75. if mode == 'constant' else references(sample())[mode]
        np.testing.assert_allclose(100*estimate, expected, atol=1e-12)
        np.testing.assert_allclose(estimate, base_grid(tensor, mode).numpy(), atol=1e-14)
        np.testing.assert_allclose(estimate, initial(tensor.flip(1), mode).detach().numpy().transpose(0, 2, 1))


def test_repeated_training_and_transposition():
    x = sample()
    target = np.full((3, 3, 3), 50.)
    pairs = np.array(['a', 'b', 'b'])
    first = learn(x, target, pairs, x, steps=4, seeds=(41,))
    second = learn(x, target, pairs, x[:, ::-1], steps=4, seeds=(41,))
    assert first.shape == target.shape and np.isfinite(first).all()
    np.testing.assert_allclose(first, second.transpose(0, 2, 1), atol=1e-5)
    assert np.abs(first-references(x)['isotonic']).max() > 0.01


def test_reject_incomplete_and_hidden_values():
    with pytest.raises(ValueError):
        references(np.zeros((1, 3, 3)))
    with pytest.raises(ValueError):
        learn(sample(), np.full((3, 3, 3), np.nan), np.array(['a', 'b', 'c']), sample(), steps=1)
    with pytest.raises(ValueError):
        base_grid(torch.ones((2, 2, 3)), 'unknown')
