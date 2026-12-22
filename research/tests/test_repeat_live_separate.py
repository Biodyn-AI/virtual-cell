"""Synthetic controls for image incidence and cell-specific division risk."""

import numpy as np
import pytest

from scripts.repeat_live_separate import fit, predict


def test_known_optima_match_equal_field_not_equal_row_weighting():
    # One sparse field and one larger field. A constant forecast of 1/2 is
    # optimal for equal fields, while the cell-weighted rate would be 3/4.
    prob = np.tile([0., 1.], (4, 1))
    field, hour, y = ["a", "b", "b", "b"], [2., 2., 2., 4.], [0, 1, 1, 1]
    for mode in (False, True):
        weights = fit(prob, field, hour, y, separate=mode)
        np.testing.assert_allclose(weights, .5)
        np.testing.assert_allclose(predict(prob, field, hour, weights), .5)


def test_separated_optimum_beats_shared():
    # Mean of A is correct, B supplies the stronger within-image contrast.
    prob = np.array([[.5, 0.], [.5, .6], [.5, 0.], [.5, .6]])
    field, hour = np.array([3, 3, 3, 3]), np.array([0, 0, 2, 2])
    y = np.array([0, 1, 0, 1])
    w = fit(prob, field, hour, y)
    np.testing.assert_allclose(w, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(predict(prob, field, hour, w), [.2, .8, .2, .8])
    common = fit(prob, field, hour, y, separate=False)
    np.testing.assert_allclose(common, [[0., 1.], [0., 1.]], atol=1e-10)
    np.testing.assert_array_equal(predict(prob, field, hour, common), prob @ common[0])


def test_projection_preserves_each_image_mean_in_both_clipping_directions():
    field = np.array([2, 2, 2, 2, 2, 2, 8, 8, 8, 8])
    hour = np.array([3, 3, 3, 4, 4, 4, 3, 3, 3, 4])
    prob = np.array([[.1, 0.], [.1, .6], [.1, .8],
                     [.9, 1.], [.9, .4], [.9, .2],
                     [.5, 0.], [.5, .5], [.5, 1.], [.7, 0.]])
    actual = predict(prob, field, hour, np.eye(2))
    np.testing.assert_allclose(actual, [0., .05, .25, 1., .95, .75, 0., .5, 1., .7], atol=1e-14)
    assert np.all((0 <= actual) & (actual <= 1))
    order = np.random.default_rng(42).permutation(len(field))
    np.testing.assert_allclose(predict(prob[order], field[order], hour[order], np.eye(2)),
                               actual[order], atol=1e-14)
    for fixed in [0., 1.]:
        prob[:, 0] = fixed
        np.testing.assert_array_equal(predict(prob, field, hour, np.eye(2)), np.full(len(field), fixed))


@pytest.mark.parametrize("separate", [False, True])
def test_direct_unprojected_kkt_with_duplicate_and_correlated_methods(separate):
    rng = np.random.default_rng(44)
    n = 991
    field = rng.choice([8, 21, 33], n, p=[.1, .6, .3])
    hour = rng.integers(10, size=n) / 2
    y = rng.random(n) < .02
    p = rng.random((n, 13))*.025
    p[:, 2] = p[:, 0] + 1e-10
    p[:, 3] = p[:, 1]
    weights = fit(p, field, hour, y, separate=separate)
    assert weights.shape == (2, p.shape[1]) and weights.min() >= 0
    np.testing.assert_allclose(weights.sum(1), 1., rtol=0., atol=1e-14)
    means = np.empty_like(p)
    for f, h in set(zip(field, hour)):
        same = (field == f) & (hour == h)
        means[same] = p[same].mean(0)
    error = means @ weights[0] + (p-means) @ weights[1] - y
    for x, w in ([(means, weights[0]), (p-means, weights[1])] if separate else [(p, weights[0])]):
        slope = np.mean([(x[field == f]*error[field == f, None]).mean(0)
                         for f in np.unique(field)], axis=0)
        assert w @ slope - slope.min() < 1e-11
    if not separate:
        np.testing.assert_array_equal(weights[0], weights[1])
        np.testing.assert_array_equal(predict(p, field, hour, weights), p @ weights[0])


def test_tiny_scale_and_single_method():
    p = np.array([[1e-9, 2e-9], [4e-9, 0.]])
    w = fit(p, [0, 0], [1, 2], [0, 0])
    # min (2-a)^2 + (4*a)^2
    assert w[0, 0] == pytest.approx(2/17, abs=1e-10)
    one = fit(p[:, :1], [1, 1], [0, 1], [0, 0])
    np.testing.assert_array_equal(one, np.ones((2, 1)))


def test_nearly_singular_face_uses_the_better_boundary():
    p = np.tile([.02, .02+1e-11, .02+1e-6], (2, 1))
    w = fit(p, [1, 1], [1, 1], [0, 0])
    assert p[0] @ w[0] == pytest.approx(.02, abs=1e-14)


def test_invalid_inputs():
    p = np.eye(2)
    for bad in [p.ravel(), p[:1], p[:, :0], p*2., -p, p*np.nan]:
        with pytest.raises(ValueError):
            fit(bad, [1, 1], [0, 0], [0, 1])
    for bad in [[1], [1, .5], [1, np.nan]]:
        with pytest.raises(ValueError):
            fit(p, [1, 1], [0, 0], bad)
    for bad in [p[:1], -p, p*2., p*np.nan]:
        with pytest.raises(ValueError):
            predict(p, [1, 1], [0, 0], bad)
    with pytest.raises(ValueError):
        predict(p, [1, 1], [0, np.nan], p)
