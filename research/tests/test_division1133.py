import numpy as np
from scripts import division1133 as correction


def test_clipping_preserves_the_count_and_leaves_singletons():
    base = np.array([.01, .01, 0., .98, .5])
    delta = np.array([1., -1., -.4, .4, 50.])
    groups = np.array([0, 0, 1, 1, 2])
    p = correction.redistribute(base, delta, groups)
    assert np.all((0 <= p) & (p <= 1))
    np.testing.assert_allclose(p, [.02, 0., 0., .98, .5], atol=1e-12)


def test_another_image_cannot_move_a_forecast_and_common_shift_cancels():
    base = np.array([.3, .4, .5, .6])
    groups = np.array([1, 1, 0, 0])
    diff = np.array([.2, -.1, .6, -.8])
    p = correction.redistribute(base, diff, groups)
    diff[:2] += .2
    diff[2:] = 0
    q = correction.redistribute(base, diff, groups)
    np.testing.assert_allclose(p[:2], q[:2])
    np.testing.assert_allclose(q[2:], base[2:])
