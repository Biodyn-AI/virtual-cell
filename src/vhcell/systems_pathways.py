"""Estimate transferable RNA responses using independent panels of pathway members."""
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor

NAMES = ('path_slope', 'path_phase', 'path_focal', 'path_events', 'path_rewired',
         'path_ridge', 'path_direct', 'path_squared', 'path_consensus')


def memberships(folder, genes):
    """Project archived Reactome sets onto the exact common symbols, once per distinct set."""
    index = {name: i for i, name in enumerate(genes)}
    if len(index) != len(genes):
        raise ValueError('Duplicate symbol')
    projected = set()
    with ZipFile(folder / 'ReactomePathways.gmt.zip') as archive:
        for line in archive.read('ReactomePathways.gmt').decode().splitlines():
            _, event, *members = line.split('\t')
            if event.startswith('R-HSA-'):
                positions = tuple(sorted({index[g] for g in members if g in index}))
                if 9 <= len(positions) <= 300:
                    projected.add(positions)
    sets = sorted(projected)
    row = [i for members in sets for i in members]
    col = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
    return sparse.csr_matrix((np.ones(len(row)), (row, col)), shape=(len(genes), len(sets)))


def groups(n):
    folds = np.empty(n, dtype=int)
    folds[np.random.default_rng(608).permutation(n)] = np.arange(n) % 4
    return folds


def rewire(mapping, folds):
    rng = np.random.default_rng(1608)
    order = np.arange(len(folds))
    degree = mapping.getnnz(axis=1)
    for group in range(4):
        for count in np.unique(degree[folds == group]):
            rows = np.flatnonzero((folds == group) & (degree == count))
            order[rows] = rng.permutation(rows)
    return mapping[order]


def interpolate(times, y, query):
    """Support can differ by gene. Include the zero-minute anchor even for an empty row."""
    out = np.empty((len(y), len(query)))
    for i, row in enumerate(y):
        finite = np.isfinite(row)
        out[i] = np.interp(query, np.r_[0, times[finite]], np.r_[0, row[finite]])
    return out


def _window(times, y, clock):
    offsets = (clock[:, None] * np.array([.5, 1., 2.])).ravel()
    return interpolate(times, y, offsets).reshape(len(y), len(clock), 3)


def pseudo(training):
    """All genes lose the held assay or clock before any independent event summaries."""
    cases = []
    for i, (_, clock, observed) in enumerate(training):
        if len(training) == 2:
            _, times, available = training[1-i]
            wave = _window(times, available, clock)
        else:
            wave = np.empty((*observed.shape, 3))
            for k in range(len(clock)):
                keep = np.arange(len(clock)) != k
                wave[:, k:k+1] = _window(clock[keep], observed[:, keep], clock[k:k+1])
        cases.append((clock, wave, observed.copy()))
    return cases


def event_terms(wave, mapping, folds, group):
    """Return one event summary per gene and clock, with a separate agreement block."""
    n, clocks, _ = wave.shape
    means = []
    valid = np.ones(mapping.shape[1], dtype=bool)
    variance = 1e-8
    for offset in (2, 3):
        panel = folds == (group+offset) % 4
        assignments = mapping[panel].T
        size = np.asarray(assignments.sum(axis=1))
        valid &= size[:, 0] >= 2
        clipped = np.clip(wave[panel].reshape(panel.sum(), -1), -3, 3)
        means.append((assignments @ clipped)/np.maximum(1, size))
        variance = variance + clipped.var(axis=0)/np.maximum(1, size)
    a, b = means
    mid = (a+b)/2
    quality = np.maximum(0., 2*a*b)/(a*a + b*b + variance)
    size = np.asarray(mapping.sum(axis=0)).ravel()
    weights = mapping @ sparse.diags(valid/np.sqrt(size))
    total = np.asarray(weights.sum(axis=1))
    count = np.asarray(mapping @ valid.astype(float))
    count = np.broadcast_to(count[:, None, None], (n, clocks, 1))

    def average(values):
        return ((weights @ values)/np.where(total>0, total, 1.)).reshape(n, clocks, 3)

    plain, aligned = average(mid), average(mid*quality)
    current = wave[:, :, 1:2]
    base = np.concatenate((count, plain, average(abs(mid)), plain[:, :, 1:2]*current), axis=2)
    agreement = np.concatenate((average(quality), aligned, aligned[:, :, 1:2]*current,
                                aligned[:, :, 1:2]-aligned[:, :, :1]), axis=2)
    return base, agreement


def _features(clock, wave, mapping, shuffled, folds, group, keep):
    before, now, after = wave.transpose(2, 0, 1)
    rise, fall = now-before, after-now
    own = np.stack((np.broadcast_to(clock, now.shape), before, now, after, rise, fall,
                    abs(now), before*now, now*after, abs(rise-fall)), axis=2)
    event, quality = event_terms(wave, mapping, folds, group)
    randomized = event_terms(wave, shuffled, folds, group)
    return np.concatenate([block[keep] for block in (own, event, quality, *randomized)], axis=1)


def multiplier(x, y, w):
    """Exact constrained weighted L1 slope with no intercept."""
    nonzero = x != 0
    if not nonzero.any():
        return 0.
    ratio = y[nonzero]/x[nonzero]
    order = np.argsort(ratio, kind='stable')
    cumulative = np.cumsum((w[nonzero]*abs(x[nonzero]))[order])
    return np.clip(ratio[order[np.searchsorted(cumulative, cumulative[-1]/2)]], 0., 1.)


def ridge(x, y, w, test):
    center = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x-center)**2, axis=0, weights=w))
    scale = np.where(scale>1e-12, scale, 1.)
    z = (x-center)/scale
    intercept = np.average(y, weights=w)
    gram = z.T @ (w[:, None]*z) + .01*w.sum()*np.eye(z.shape[1])
    coefficients = np.linalg.solve(gram, z.T @ (w*(y-intercept)))
    return intercept + (test-center)/scale @ coefficients


def _fit(x, y, w, test):
    """Jointly reconstruct the exact controls and nominee for one calibration group."""
    if not len(y):
        raise ValueError('Calibration group has no responses')
    w = w/w.mean()
    slope = multiplier(x[:, 2], y, w)
    residual = y-slope*x[:, 2]
    offset = slope*test[:, 2]
    phase = offset.copy()
    for part in range(3):
        fit = np.searchsorted([30, 90], x[:, 0]) == part
        rows = np.searchsorted([30, 90], test[:, 0]) == part
        if fit.any():
            phase[rows] = multiplier(x[fit, 2], y[fit], w[fit])*test[rows, 2]

    def boosted(columns, direct=False, squared=False):
        predictor = HistGradientBoostingRegressor(
            loss='squared_error' if squared else 'absolute_error', max_iter=64,
            learning_rate=.06, max_leaf_nodes=8, min_samples_leaf=64,
            l2_regularization=1., max_bins=128, early_stopping=False, random_state=608)
        predictor.fit(x[:, columns], y if direct else residual, sample_weight=w)
        return predictor.predict(test[:, columns]) + (0. if direct else offset)

    # Concatenation order is focal (10), event (8), agreement (8), shuffled (16).
    full = slice(26)
    return np.stack((offset, phase, boosted(slice(10)), boosted(slice(18)),
                     boosted(np.r_[0:10, 26:42]), offset+ridge(x[:, full], residual, w, test[:, full]),
                     boosted(full, direct=True), boosted(full, squared=True), boosted(full)))


def forecasts(training, genes, minutes, mapping):
    """Return one finite [gene, time] forecast per registered arm, recipient-free."""
    n = len(genes)
    if n < 8 or mapping.shape[0] != n or len(training) not in (1, 2):
        raise ValueError('Unexpected design')
    for labels, clock, y in training:
        if (not np.array_equal(genes, labels) or y.shape != (n, len(clock)) or
                len(clock)<2 or min(clock)<=0 or (np.diff(clock)<=0).any() or np.isinf(y).any()):
            raise ValueError('Invalid source panel')
    folds = groups(n)
    shuffled = rewire(mapping, folds)
    examples = pseudo(training)
    application = [(t, _window(t, y, t), y) for _, t, y in training]
    out = np.empty((len(NAMES), n, len(minutes)))
    for group in range(4):
        predict = folds == group
        calibration = folds == (group+1) % 4
        features, labels, weights = [], [], []
        for t, wave, y in examples:
            eligible = calibration[:, None] & np.isfinite(y)
            if eligible.any():
                features.append(_features(t, wave, mapping, shuffled, folds, group, eligible))
                labels.append(y[eligible])
                weights.append(np.full(eligible.sum(), 1./eligible.sum()))
        if not labels:
            raise ValueError('No finite calibration responses')
        query = [_features(t, wave, mapping, shuffled, folds, group,
                           np.broadcast_to(predict[:, None], y.shape)) for t, wave, y in application]
        predicted = _fit(np.vstack(features), np.concatenate(labels), np.concatenate(weights), np.vstack(query))
        start = 0
        out[:, predict] = 0.
        for block, (t, _, y) in zip(query, application):
            end = start+len(block)
            knots = predicted[:, start:end].reshape(len(NAMES), predict.sum(), len(t))
            knots[:, ~np.isfinite(y[predict])] = np.nan
            aligned = interpolate(t, knots.reshape(-1, len(t)), minutes)
            out[:, predict] += aligned.reshape(len(NAMES), predict.sum(), len(minutes))/len(training)
            start = end
    return dict(zip(NAMES, out))
