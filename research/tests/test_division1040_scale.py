import numpy as np
from scipy.special import expit
from scripts import division1040_scale as d


def test_separated_losses_and_interpolation_bound():
    a = np.array([-.8, 1, .2, .4, -1.])
    step = np.array([-1., .3, -.75, .1, 0])
    birth = np.array([0, 0, 1, 1, 0])
    y = np.array([1., 0, 0, 1, 0])
    field = np.array([1, 1, 2, 2, 2])
    grid = np.linspace(0, 2, 11)
    curves, error = d.costs(a, step, birth, y, field, grid)
    weights = np.array([1/4, 1/4, 1/6, 1/6, 1/6])
    for t in (0, .13, 1., 1.49, 2.):
        exact = weights * (expit(a + t * step) - y)**2
        grouped = [exact[[0,4]].sum(), *exact[1:4]]
        estimate = np.array([np.interp(t, grid, row) for row in curves])
        assert sum(abs(grouped-estimate)) <= error+1.e-14
        if t in (0, 1., 2.):
            np.testing.assert_allclose(estimate, grouped, atol=1e-14)


def test_common_optimum_is_bounded_even_between_grid_points():
    grid = np.linspace(0, 2, 11)
    # First scale opposed by site, second scale benefits both.
    curves = np.array([[grid, grid], [1.-grid, grid], [-grid, -grid]])
    check = d.limits(curves, np.zeros(3), grid)
    assert 2.4-1e-9 <= check['worst'] <= 2.5
    assert 2.5-1e-9 <= check['upper'] <= 2.5+1e-7
    assert check['gains'][2] == -sum(check['scales'])
    np.testing.assert_allclose(check['local_upper'], [4., 3., 0.])
    np.testing.assert_allclose(check['local_gains'], [[4., 1., -4.],[2., 3., -2.],[0., 1., 0.]])
