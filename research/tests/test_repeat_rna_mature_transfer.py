import numpy as np
import pytest

from repeat_rna_mature_transfer import observations, transfer_target


def test_two_early_count_pairs_and_fractional_inverse():
    counts = np.array([[60, 100, 30, 100], [3, 5, 1, 5]])
    x, predictions = observations(counts, np.zeros(2), np.full(2, 0.1))
    assert np.isfinite(x).all()
    assert np.allclose(predictions["exponential"][0], (30.5 / 101) ** 2 / (60.5 / 101))
    assert np.array_equal(predictions["joint"], predictions["no_identity"])
    for mode in ("direct", "additive", "fractional"):
        offset, scale = transfer_target(mode, predictions["joint"], predictions["persistence"])
        y = np.array([0.17, 0.25])
        assert np.allclose(offset + scale * ((y - offset) / scale), y)


def test_refuse_nonphysical_inputs():
    with pytest.raises(ValueError):
        observations(np.array([[6, 5, 2, 20]]), np.zeros(1), np.ones(1))
