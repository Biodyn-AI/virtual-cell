"""Hindsight bounds on middle-dose corrections, without any assay records."""
import numpy as np
import pytest

from scripts import repeat_viability_midpoint_limits as limits


def test_axis_sign_and_reversal():
    x = np.array([[100., 90., 100.], [100., 90., 100.]])
    p = np.full(5, 65.)
    # u=6 and v=-6 cancel at the center. Only u is allowed in the directional class.
    t = p+np.array([-6., 6., 0., 6., -6.])
    directional, free = limits.axis_errors(p, t, x, bounded=True)
    assert free == 0.
    assert directional == pytest.approx((12.+5.4)/5.)
    transpose = [1, 0, 2, 4, 3]
    assert limits.axis_errors(p[transpose], t[transpose], x[::-1], bounded=True) == (directional, free)
    x[1, 1] = 110.
    t[2] = p[2]+.6
    np.testing.assert_allclose(limits.axis_errors(p, t, x, bounded=True), 0., atol=1.e-12)


def test_dose_bounds_clipping_and_flat_faces():
    x = np.array([[100., 100., 100.]]*2)
    p = np.array([98., 98., 99., 98., 98.])
    t = np.full(5, 100.)
    assert limits.axis_errors(p, t, x, bounded=True) == pytest.approx((1.8, 0.))
    assert limits.axis_errors(p, t, x, bounded=False) == pytest.approx((1.8, .6))
    # Every corner of the feasible shift box has the same objective.
    assert limits.axis_errors(p, t, np.zeros_like(x), bounded=True) == pytest.approx((1.8, 1.8))
    # With a one-point starting level the floor is active at optimum.
    p = np.ones(5)
    assert limits.axis_errors(p, np.zeros(5), x, bounded=True) == pytest.approx((1., 0.))
    assert limits.axis_errors(p, np.full(5, 91.), x, bounded=False) == pytest.approx((90., 66.))


def test_log_odds_segment_ray_and_exact_ties():
    x = np.full((2, 3), 50.)
    d = np.array([80., 20., 80., 20.])
    # Midpoints on a log-odds scale give Q=(50,80,50,20,50).
    p = np.array([60., 55., 50., 30., 40.])
    y = np.array([45., 67., 47., 34., 70.])
    segment, ray, ties = limits.odds_errors(p, y, x, d, bounded=True)
    assert (segment, ray, ties) == pytest.approx(((5.+3.+4.+20.)/5., (3.+4.)/5., 1))
    # An unbounded screen can move past C on the ray. A bounded screen cannot.
    for bounded, expected in [(False, 0.), (True, 20.)]:
        assert limits.odds_errors(np.full(5, 75.), np.full(5, 120.), x, np.full(4, 100.),
                                  bounded=bounded) == pytest.approx((20., expected, 0))
    almost = np.full(5, np.nextafter(50., 0.))
    assert limits.odds_errors(almost, np.full(5, 60.), x, np.full(4, 50.),
                              bounded=True) == pytest.approx((10., 0., 0))


def test_uniform_improvement_and_missing_input():
    assert limits.uniform_requirement(-25.) == pytest.approx(20.)
    assert limits.uniform_requirement(5.) == 0.
    with pytest.raises(ValueError):
        limits.axis_errors(np.zeros(5), np.zeros(4), np.ones((2, 3)), bounded=True)
    with pytest.raises(ValueError):
        limits.odds_errors(np.zeros(5), np.zeros(5), np.full((2, 3), np.nan), np.ones(4),
                           bounded=True)
