"""Bounds on shared monotone calibration, retaining only aggregate losses."""
import numpy as np
from scipy.optimize import isotonic_regression
from scipy.sparse import csr_matrix

M, U = 2**34, 2**18
SCALE = M * U
MAX_DRAWSIZE = 275
CLOCKS = np.arange(36, 48, 2)


def bracket(w, e, q):
    """Integer supporting plane and feasible witness on ordered blocks of groups."""
    if (w.shape != e.shape or w.shape != q.shape or w.ndim != 2 or
            any(a.dtype != np.int64 for a in (w, e, q)) or
            not (0 <= q.min() <= q.max() <= U) or np.any(np.diff(q, axis=1) < 0)
            or np.any(e < 0) or np.any(e > w) or np.any(w.sum(1) > MAX_DRAWSIZE*M)):
        raise ValueError('Expected ordered grid probabilities with bounded signed masses')
    product = w * q
    square = ((product + U - 1) // U) * q
    # The minimum of the linear objective over the monotone cube is realized
    # at a suffix of ones, possibly empty. Evaluate all suffix sums exactly.
    difference = product - e*U
    suffix = np.cumsum(difference[:, ::-1], axis=1).min(axis=1, initial=0)
    lower = np.sum(e*U - square, axis=1) + 2*suffix
    upper = np.sum(e*U + square - 2*e*q, axis=1)
    return np.column_stack((lower.clip(0), upper))


def solve(w, e):
    """A numerical fit proposes an integer witness. Its accuracy cannot invalidate the bounds."""
    q = np.zeros_like(w)
    for k in np.flatnonzero(e.sum(1)):
        mask = w[k] > 0
        size = w[k, mask].astype(float)
        rates = e[k, mask] / size
        proposed = isotonic_regression(rates, weights=size).x
        q[k, mask] = np.rint(U*proposed).astype(np.int64)
    # Zero-weight groups are unconstrained by loss. Fill with their predecessor.
    return bracket(w, e, np.maximum.accumulate(q, axis=1))


def groups(s, y):
    """Attach following negative groups to each event-bearing group, respecting ties."""
    _, distinct = np.unique(s, return_inverse=True)
    event = np.zeros(distinct.max()+1, dtype=bool)
    event[distinct[y]] = True
    return np.cumsum(event)[distinct]


def pooled(s, y, rec, mass, mult, check):
    """Evaluate every resampled recording mixture on common ordered groups."""
    bucket = groups(s, y)
    shape = (bucket.max()+1, len(mass))
    def count(ids):
        return csr_matrix((mass[rec[ids]], (bucket[ids], rec[ids])), shape=shape)
    weights = count(slice(None))
    events = count(y)
    loss = np.zeros((len(mult), 2), dtype=np.int64)
    for i in range(0, len(mult), 128):
        if i % 2048 == 0:
            check()
        rows = slice(i, i+128)
        sample = np.ascontiguousarray(mult[rows].T)
        loss[rows] = solve((weights @ sample).T, (events @ sample).T)
    return loss


def local(s, y, rec, hour, mass, split_clock):
    """Recording-specific optima do not depend on other recordings' multiplicities."""
    key = 100*rec + (hour if split_clock else 0)
    order = np.argsort(key)
    loss = np.zeros((len(mass), 2), dtype=np.int64)
    for ids in np.split(order, 1 + np.flatnonzero(np.diff(key[order]))):
        if not y[ids].any():
            continue
        r = rec[ids[0]]
        bucket = groups(s[ids], y[ids])
        counts = np.bincount(bucket)
        events = np.bincount(bucket[y[ids]], minlength=len(counts))
        loss[r] += solve(counts[None]*mass[r], events[None]*mass[r])[0]
    return loss


def bounds(s, y, rec, hour, mult, kind='global', check=lambda: None):
    """Return integer limits. Divide each row by SCALE times draw size for Brier error."""
    if (mult.ndim != 2 or mult.dtype != np.int64 or not len(mult) or mult.min() < 0
            or mult.max() > MAX_DRAWSIZE or mult.shape[1] > MAX_DRAWSIZE
            or mult.sum(1).min() < 1 or mult.sum(1).max() > MAX_DRAWSIZE
            or not np.array_equal(np.unique(rec), np.arange(mult.shape[1]))
            or not (s.shape == y.shape == rec.shape == hour.shape == (len(s),))
            or not np.isin(y, [0, 1]).all() or not np.isin(hour, CLOCKS).all()
            or not (0. <= s.min() <= s.max() <= 1.)):
        raise ValueError('Expected the historical roster and integer recording multiplicities')
    y = y.astype(bool)
    n = np.bincount(rec)
    mass = M // n
    if kind == 'global':
        limits = pooled(s, y, rec, mass, mult, check)
    elif kind == 'clock':
        limits = np.zeros((len(mult), 2), dtype=np.int64)
        for t in CLOCKS:
            ids = hour == t
            if y[ids].any():
                limits += pooled(s[ids], y[ids], rec[ids], mass, mult, check)
    elif kind in ('recording', 'image'):
        limits = mult @ local(s, y, rec, hour, mass, kind == 'image')
    else:
        raise ValueError('Unknown sharing rule')
    # Each dropped fractional unit has loss at most one. A zero function
    # gives an exact zero upper bound on draws containing no witnessed split.
    limits[:, 1] += (mult @ (M - mass*n))*U
    limits[(mult @ np.bincount(rec[y], minlength=len(n))) == 0] = 0
    assert np.all(limits[:, 0] <= limits[:, 1])
    assert np.all(limits[:, 1] <= mult.sum(1)*SCALE)
    return limits


def weights_by_draw(y, rec, hour, mult):
    """Use a six-clock calendar even if an endpoint leaves a clock empty."""
    def counts(mask):
        block = np.stack([np.bincount(rec[mask & (hour == t)], minlength=mult.shape[1])
                          for t in CLOCKS], axis=1)
        return mult @ block
    n = counts(np.ones(len(y), dtype=bool))
    k = counts(y.astype(bool))
    return dict(empty=np.sum(n == 0, axis=1), negative=np.sum((n > 0) & (k == 0), axis=1),
                events=k.sum(1), cases=n.sum(1))


def upper_losses(p, names, rivals, y, rec):
    """Dyadic upper loss per recording for each selected single or equal pair."""
    grid = 2**23
    size = np.bincount(rec)
    if (size.min() <= 0 or size.max() > 100000 or len(size) > MAX_DRAWSIZE
            or p.dtype != np.float64 or not 0. <= p.min() <= p.max() <= 1.):
        raise ValueError('Out of range for exact fixed-point calculation')
    # n * 2^46 + n < 2^63 even at the maximum allowed recording size.
    order = np.argsort(rec)
    starts = np.cumsum(size) - size
    losses = np.empty((len(size), len(rivals)), dtype=np.int64)
    for j, name in enumerate(rivals):
        keys = name.split('+')
        if len(keys) not in (1, 2):
            raise ValueError('Expected a single or equal pair')
        errors = np.zeros(len(y), dtype=np.int64)
        for k in keys:
            value = grid * p[:, names.index(k)]
            errors += np.where(y, grid - np.floor(value), np.ceil(value)).astype(np.int64)
        errors = (errors + len(keys) - 1) // len(keys)
        total = np.add.reduceat((errors*errors)[order], starts)
        losses[:, j] = ((total + size - 1) // size) * (SCALE // grid**2)
    return losses


def upward(num, den):
    """Round a signed ratio outwards, including the integer-to-binary64 conversion."""
    top = np.nextafter(num.astype(float), np.inf)
    bottom = np.nextafter(den.astype(float), np.where(num < 0, np.inf, -np.inf))
    return np.where(num == 0, 0., np.nextafter(top / bottom, np.inf))


def ceilings(rival_upper, fitted_lower, draw_size):
    """Absolute and relative upper limits on savings for a common fitted curve."""
    delta = rival_upper - fitted_lower
    gain = upward(delta, draw_size*SCALE)
    pct = np.full(len(gain), np.nan)
    active = rival_upper > 0
    frac = upward(delta[active], rival_upper[active])
    pct[active] = np.where(frac == 0, 0., np.nextafter(100.*frac, np.inf))
    return gain, pct
