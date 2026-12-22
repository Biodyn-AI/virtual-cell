"""Independent upper bounds for finite, zero-balance linear flux problems."""

from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR

import numpy as np
from scipy.sparse import csc_matrix


def weak_dual_upper_bound(matrix, bounds, objective, equality_prices):
    """Bound max(c·v) given S·v=0 and finite l<=v<=u, for ANY prices.

    Write r=c-S.T·y. Every feasible objective equals r·v, which is at most
    sum(max(r[j]*l[j], r[j]*u[j])). The prices need not be optimal duals.
    Directed 80-digit decimal operations enclose the exact supplied binary64
    coefficients and chosen prices, including cancellation and signed bounds.
    This proves an upper bound for that ideal LP, not exact feasibility of a
    separately computed floating-point primal point or biological calibration.
    """
    if any(np.iscomplexobj(value) for value in [matrix, bounds, objective, equality_prices]):
        raise ValueError('Real finite linear-problem inputs are required')
    matrix = csc_matrix(matrix, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    objective = np.asarray(objective, dtype=float)
    prices = np.asarray(equality_prices, dtype=float)
    if (bounds.shape != (matrix.shape[1], 2) or objective.shape != (matrix.shape[1],)
            or prices.shape != (matrix.shape[0],)
            or any(not np.all(np.isfinite(value)) for value in [matrix.data, bounds, objective, prices])
            or np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError('A complete finite zero-balance matrix, bounds, objective and price vector are required')
    lower_context = Context(prec=80, rounding=ROUND_FLOOR)
    upper_context = Context(prec=80, rounding=ROUND_CEILING)
    total = Decimal(0)
    for column in range(matrix.shape[1]):
        lower = upper = Decimal.from_float(float(objective[column]))
        for position in range(matrix.indptr[column], matrix.indptr[column+1]):
            coefficient = Decimal.from_float(float(matrix.data[position]))
            price = Decimal.from_float(float(prices[matrix.indices[position]]))
            product_lower = lower_context.multiply(coefficient, price)
            product_upper = upper_context.multiply(coefficient, price)
            lower = lower_context.subtract(lower, product_upper)
            upper = upper_context.subtract(upper, product_lower)
        limits = [Decimal.from_float(float(value)) for value in bounds[column]]
        corners = [upper_context.multiply(residual, limit) for residual in [lower, upper] for limit in limits]
        total = upper_context.add(total, max(corners))
    return total
