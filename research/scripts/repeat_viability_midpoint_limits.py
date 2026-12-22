"""Hindsight limits for two correction families on historical 72-hour grids.

These functions require the held answers. They return only bounds on errors,
never hypothetical shifts, interpolation weights or corrected forecasts.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import combinations
from math import prod

import numpy as np


def _inputs(p, y, x, bounded):
    if (np.shape(p) != (5,) or np.shape(y) != (5,) or np.shape(x) != (2, 3)
            or not all(np.isfinite(v).all() for v in (p, y, x))
            or np.min(p) < 0. or (bounded and np.max(p) > 100.)):
        raise ValueError('Require a complete grid and a forecast within reporting limits')
    return tuple([Fraction(float(z)) for z in v] for v in (p, y, x[0], x[1]))


def axis_errors(p, y, x, *, bounded):
    """Minimize five-well MAE with independent signed or free middle shifts.

    The minimum of the clipped piecewise-affine loss occurs at a vertex of
    some linear region. Enumerate intersections in rational arithmetic,
    including boundaries of both the unrestricted and restricted boxes.
    """
    base, target, first, second = _inputs(p, y, x, bounded)

    def scale(row):
        return [Fraction(min(100, max(0, v)), 100) for v in row]

    a, b = scale(first), scale(second)
    effects = [(0, a[0]), (b[0], 0), (b[1], a[1]), (b[2], 0), (0, a[2])]
    directions = [s[0]+s[2]-2*s[1] for s in (first, second)]

    def allowed(shift, direction):
        return shift == 0 or shift*direction > 0

    # A line (l,r,c) denotes l*u + r*v = c. The middle lines through
    # zero represent directional faces, including a zero-width interval.
    lines = [(1, 0, c) for c in (-20, 0, 20)]+[(0, 1, c) for c in (-20, 0, 20)]
    for (l, r), prediction, truth in zip(effects, base, target, strict=True):
        knots = [0, truth, 100] if bounded else [0, truth]
        lines.extend((l, r, k-prediction) for k in knots)

    def reported(value):
        return max(0, min(100, value) if bounded else value)

    directed = free = sum(abs(v-t) for v, t in zip(base, target, strict=True))
    for (l, r, c), (i, j, k) in combinations(lines, 2):
        determinant = l*j-i*r
        if not determinant:
            continue
        u = Fraction(c*j-k*r, determinant)
        v = Fraction(l*k-i*c, determinant)
        if abs(u) > 20 or abs(v) > 20:
            continue
        loss = sum(abs(reported(z+s*u+t*v)-truth)
                   for z, truth, (s, t) in zip(base, target, effects, strict=True))
        free = min(free, loss)
        if allowed(u, directions[0]) and allowed(v, directions[1]):
            directed = min(directed, loss)
    return float(directed/5), float(free/5)


def odds_errors(p, y, x, corners, *, bounded):
    """Return segment and ray MAE bounds and the exact number of zero-length rays.

    Products of smoothed odds are rational, so comparisons of a reference
    with the starting point are exact even when the two nearly coincide.
    Compute the segment length using 64-digit square roots.
    """
    base, target, first, second = _inputs(p, y, x, bounded)
    if np.shape(corners) != (4,) or not np.isfinite(corners).all():
        raise ValueError('Four measured corners required')
    d = [Fraction(float(t)) for t in corners]
    ceiling = Fraction(100) if bounded else max([Fraction(100)]+first+second+d)

    def odds(value):
        t = min(ceiling, max(Fraction(0), value))
        return (1+t)/(1+ceiling-t)

    def decimal(value):
        return Decimal(value.numerator)/Decimal(value.denominator)

    segment = Decimal(0)
    ray = Fraction(0)
    ties = 0
    endpoints = [(0, 1), (0, 2), (0, 1, 2, 3), (1, 3), (2, 3)]
    with localcontext() as ctx:
        ctx.prec = 64
        for indices, z, truth in zip(endpoints, base, target, strict=True):
            ratio = prod(odds(d[i]) for i in indices)
            root = decimal(ratio).sqrt()
            if len(indices) == 4:
                root = root.sqrt()
            reference = (decimal(ceiling)+2)*root/(1+root)-1
            start = decimal(z)
            low, high = sorted([start, reference])
            segment += max(Decimal(0), low-decimal(truth), decimal(truth)-high)
            diff = ratio-odds(z)**len(indices) if z <= ceiling else -1
            ties += int(diff == 0)
            if diff*(truth-z) > 0:
                nearest = max(0, min(100, truth) if bounded else truth)
            else:
                nearest = z
            ray += abs(nearest-truth)
        return float(segment/5), float(ray/5), ties


def uniform_requirement(lower_percentage):
    """Threshold in percent. A positive lower limit requires strict improvement."""
    if lower_percentage >= 0.:
        return 0.
    return -100.*lower_percentage/(100.-lower_percentage)
