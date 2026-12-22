"""Known-answer checks on the count conversion of fixed rank forecasts."""
import numpy as np
import pytest
from scipy.special import ndtr
from scripts.repeat_five_copula import (
    latent, distribution, literal, probabilities, check, signature,
)


def test_center_spread_and_expected_percentile():
    x = np.array([[.2, .3, .7, .8], [0, 0, 1, 1], [.25]*4])
    mean, std = latent(x)
    np.testing.assert_allclose(mean.mean(1), 0, atol=1e-14)
    np.testing.assert_allclose(mean.var(1, keepdims=True) + std**2, 1, atol=1e-14)
    np.testing.assert_allclose(ndtr(mean[0] / np.sqrt(1 + std[0]**2)), x[0])
    assert std[1, 0] == pytest.approx(np.sqrt(.1 / 1.9))
    np.testing.assert_array_equal(mean[2], 0)
    assert std[2, 0] == pytest.approx(1.)


def test_constant_recovers_smoothed_personal_distribution():
    levels = np.linspace(.001, .99999, 64)
    values = distribution(np.full((2, 17), .26), levels)
    assert values.shape == (2, 17, 64)
    np.testing.assert_allclose(values, np.broadcast_to(levels, values.shape), atol=1e-14)


@pytest.mark.parametrize('counts', [0, 17, 8000])
def test_zero_tail_interior_and_repeated_ranks(counts):
    reference = np.full((128, 6), counts)
    ranks = np.array([[0, .1, .1, .5, .99, 1.], [1., 1., 1., 1., 1., 0.]])
    levels = probabilities(reference)[:, 1]
    estimates = distribution(ranks, levels)
    np.testing.assert_allclose(estimates, literal(ranks, levels), atol=1e-12)
    assert check(ranks, levels, estimates) < 1e-10
    assert np.all(np.diff(estimates[0], axis=0) <= 0)
    assert np.all(np.diff(estimates, axis=2) >= 0)
    np.testing.assert_array_equal(estimates[0, 1], estimates[0, 2])
    np.testing.assert_allclose(estimates[:, ::-1], distribution(ranks[:, ::-1], levels), atol=1e-14)


def test_independent_computation_and_signed_bytes_across_batch_sizes():
    rng = np.random.default_rng(42)
    ranks = rng.random((23, 747))
    levels = probabilities(rng.integers(0, 1000, (128, 6)))[:, 0]
    values = distribution(ranks, levels)
    np.testing.assert_allclose(values, literal(ranks, levels), atol=1e-12)
    assert check(ranks, levels, values) < 1e-10
    assert signature(values) == signature(values[:7]) + signature(values[7:])
    assert signature(values) == signature(values.astype('>f8'))
    assert signature(values) != signature(values[:, ::-1])
    values[0, 0] = 0.
    with pytest.raises(ValueError):
        check(ranks, levels, values)


def test_reject_wrong_shapes_and_out_of_range():
    levels = np.linspace(.1, .9, 64)
    for bad in ([-.01, 1], [1, np.nan], [1.01, .5], [.5]):
        with pytest.raises(ValueError):
            distribution(np.array([bad]), levels)
    for bad in (levels[::-1], levels[:-1], np.ones(64), levels * 0):
        with pytest.raises(ValueError):
            distribution(np.array([[.4, .6]]), bad)
    with pytest.raises(ValueError):
        probabilities(np.zeros((126, 6)))


def test_rank_direction_allows_one_roundoff_step_but_rejects_actual_inversions():
    levels = np.linspace(.1, .9, 64)
    ranks = np.array([[.2, .5, .5, .6, .9]])
    values = distribution(ranks, levels)
    values[0, 2, 33] = np.nextafter(values[0, 1, 33], 1.)
    assert check(ranks, levels, values) < 1e-14
    values[0, 2, 33] += 1e-13
    with pytest.raises(ValueError):
        check(ranks, levels, values)
