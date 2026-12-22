"""Use earlier cells in other recordings to estimate extra two-hour split risk."""
import numpy as np
from scipy.spatial import cKDTree
from scripts.repeat_live_affine import anchor, balanced, spatial
from scripts.repeat_live_selective import groups

ARMS = ('warning', 'physical', 'area', 'motion', 'no_low', 'no_sustain', 'no_local',
        'no_image', 'rotated', 'two', 'broad', 'uniform', 'signed', 'joint')
METHODS = tuple('prototype_' + k for k in ARMS)


def coordinates(x, z, motion):
    """All coordinates use only observations up to and including the issue image."""
    s = .5 * (z[:, 4] + z[:, 9])
    depth = np.maximum(0., -x[:, 21]-x[:, 26])
    sustained = np.maximum(0., np.minimum(-x[:, 17], (x[:, 17]-x[:, 19])/3))
    return np.column_stack([s / (s+.03), np.log1p(depth/(.05+x[:, 26])),
                            np.log1p(sustained/.05),
                            motion['joint'][:, 0]-motion['joint'][:, 1],
                            motion['image'][:, 0]-motion['image'][:, 1]])


def neighbors(train, query, donor, receiver, ix, k):
    """Exclude the receiving recording. Expand the search through every boundary tie."""
    selected = np.full((len(query), k), -1, dtype=int)
    dist = np.full((len(query), k), np.inf)
    if not len(train):
        return selected, dist
    tree = cKDTree(train)
    need = np.arange(len(query))
    width = min(len(train), k+8)
    while len(need):
        again = []
        # Bound temporary arrays even with large sets of identical warning strengths.
        chunk_size = max(1, 100000//width)
        for start in range(0, len(need), chunk_size):
            ids = need[start:start+chunk_size]
            _, take = tree.query(query[ids], k=width, workers=1)
            take = np.reshape(take, (len(ids), width))
            d2 = ((query[ids, None]-train[take])**2).sum(axis=2)
            limit = d2[:, -1].copy()
            d2[donor[take] == receiver[ids, None]] = np.inf
            order = np.lexsort((ix[take], d2), axis=1)[:, :k]
            rows = np.arange(len(ids))[:, None]
            values = d2[rows, order]
            chosen = np.where(np.isfinite(values), take[rows, order], -1)
            selected[ids, :order.shape[1]] = chosen
            dist[ids, :order.shape[1]] = values
            if width < len(train):
                again.append(ids[values[:, -1] >= limit])
        if not again:
            break
        need = np.concatenate(again)
        width = min(len(train), width*2)
    return selected, dist


def local(train, query, donor, receiver, ix, y, base, k, uniform=False):
    """When no outside donor is available return the unchanged probability."""
    if not len(train):
        return base.copy(), np.zeros_like(base)
    selected, d2 = neighbors(train, query, donor, receiver, ix, k)
    w = np.isfinite(d2).astype(float) if uniform else 1./(.01+d2)
    weighted = (w*y[selected]).sum(1)
    total = w.sum(1)
    mean = np.divide(weighted, total, out=base.copy(), where=total>0.)
    effective = np.divide(total**2, (w*w).sum(1), out=np.zeros_like(total), where=total>0.)
    return mean, effective


def calibrate(b, g, y, f):
    weights = balanced(f)
    denominator = weights @ (g*g)
    if denominator == 0:
        return 0.
    return float(np.clip(weights @ (g*(y-b))/denominator, 0., 1.))


def prepare(x, z, field, ix, y, trajectory):
    n = len(y)
    if (x.shape != (len(ix), 30) or z.shape != (len(ix), 10)
            or not np.isfinite(x).all() or np.any(x[:, 26] < 0.)
            or not 0 <= z.min() <= z.max() <= 1 or y.shape != (n,)
            or not np.isin(y, [0, 1]).all()
            or not np.array_equal(np.unique(x[:n, 0]), np.arange(24, 36, 2))
            or not np.array_equal(np.unique(x[n:, 0]), np.arange(36, 48, 2))):
        raise ValueError('Require aligned and complete forward pilot blocks')
    support, motion = spatial(trajectory, field, x[:, 0], ix)
    base_inputs = z[:, [0, 1, 4, 9]].astype(float)
    b = anchor(base_inputs, int(y.sum()))
    # Cross-fitted prior count, excluding even the held recording's event total.
    for recording in np.unique(field[:n]):
        held = field[:n] == recording
        b[:n][held] = anchor(base_inputs[:n][held], int(y[~held].sum()))
    return coordinates(x.astype(float), z.astype(float), motion), support, b


def evaluate(arm, coords, support, b, field, hours, ix, y):
    """Fit on early recipients only if the caller omits the later recipients."""
    n = len(y)
    cols = {'warning': [0], 'physical': [1, 2, 3, 4], 'area': [0, 1, 2],
            'motion': [0, 3, 4], 'no_low': [0, 2, 3, 4], 'no_sustain': [0, 1, 3, 4],
            'no_local': [0, 1, 2, 4], 'no_image': [0, 1, 2, 3]}
    values = coords[:, cols.get(arm, slice(None))]
    if arm == 'rotated':
        values = values.copy()
        for ids in groups(support, field, hours):
            ordered = ids[np.argsort(ix[ids])]
            values[ordered, 1:] = coords[np.roll(ordered, 1), 1:]
    take = np.flatnonzero(support)
    donors = take[take < n]
    k = {'two': 2, 'broad': 32}.get(arm, 8)
    matched, count = local(values[donors], values[take], field[donors], field[take],
                           ix[donors], y[donors], b[take], k, arm == 'uniform')
    g = np.zeros_like(b)
    g[take] = matched-b[take]
    if arm != 'signed':
        g = np.maximum(0., g)
    theta = calibrate(b[:n], g[:n], y, field[:n])
    estimate = b + theta*g
    w = balanced(field[:n])
    def brier(v):
        return float(w @ ((v[:n]-y)**2)/n)
    stats = dict(theta=theta, prior=brier(b), adjusted=brier(estimate),
                 early_available=len(donors), early_changed=int(np.sum(g[:n] != 0.)),
                 early_effective=float(count[:len(donors)].mean()) if len(donors) else None)
    if n < len(b):
        stats.update(query_available=len(take)-len(donors), query_changed=int(np.sum(estimate[n:] != b[n:])),
                     query_effective=float(count[len(donors):].mean()) if len(take)>len(donors) else None)
    return estimate[n:], stats


def forecasts(x, z, field, ix, y, trajectory, controls=False):
    """Default to one forecast for the label-free feasibility check."""
    features = prepare(x, z, field, ix, y, trajectory)
    columns, fits = [], {}
    for arm in (ARMS if controls else ('joint',)):
        column, info = evaluate(arm, *features, field, x[:, 0], ix, y)
        columns.append(column)
        fits['prototype_'+arm] = info
    return np.column_stack(columns), fits
