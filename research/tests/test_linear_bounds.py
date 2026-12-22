"""A numerical optimum label is distinct from an independent LP upper bound."""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vhcell.linear_bounds import weak_dual_upper_bound


def test_any_equality_price_gives_a_valid_bound_and_a_good_price_can_be_tight():
    matrix = csr_matrix([[1., -2.]])
    bounds = [[0, 1], [0, 1000]]
    assert weak_dual_upper_bound(matrix, bounds, [0, 1], [-.5]) == Decimal('.5')
    assert weak_dual_upper_bound(matrix, bounds, [0, 1], [0]) == Decimal(1000)
    assert weak_dual_upper_bound(csr_matrix([[1., 1.]]), [[-1, 0], [0, 1000]], [0, 1], [1]) == Decimal(1)


def test_outward_arithmetic_encloses_exact_binary_input_residual_bound():
    matrix = np.array([[.1, 1e-100, -3.], [1e100, -2., .2]])
    prices = [1e100, -1.]
    objective = [1., 0, -.3]
    bounds = [[-3., 4.], [-2., 0], [0, 10.]]
    exact = Fraction(0)
    for column in range(3):
        residual = Fraction.from_float(objective[column]) - sum(
            Fraction.from_float(float(matrix[row, column])) * Fraction.from_float(prices[row]) for row in range(2))
        exact += max(residual * Fraction.from_float(bound) for bound in bounds[column])
    assert Fraction(weak_dual_upper_bound(csr_matrix(matrix), bounds, objective, prices)) >= exact


@pytest.mark.parametrize('corruption', ['bad_bounds_shape', 'reversed_bounds', 'infinite_bound',
    'wrong_objective', 'bad_price_shape', 'nonfinite_matrix', 'nonfinite_prices'])
def test_bound_requires_a_complete_finite_zero_balance_problem(corruption):
    matrix, bounds, objective, prices = csr_matrix([[1., -2.]]), np.array([[0., 1], [0, 1000]]), [0., 1.], [-.5]
    if corruption == 'bad_bounds_shape':
        bounds = [[0, 1]]
    elif corruption == 'reversed_bounds':
        bounds[0] = [2, 1]
    elif corruption == 'infinite_bound':
        bounds[0, 1] = np.inf
    elif corruption == 'wrong_objective':
        objective = [1.]
    elif corruption == 'bad_price_shape':
        prices = [-.5, 0]
    elif corruption == 'nonfinite_matrix':
        matrix[0, 0] = np.nan
    else:
        prices = [np.nan]
    with pytest.raises(ValueError):
        weak_dual_upper_bound(matrix, bounds, objective, prices)
