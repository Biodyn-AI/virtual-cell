"""Transfer RNA phases estimated from coordinated signed target responses."""
import numpy as np
from scipy.sparse import csr_matrix, hstack


METHODS = ('module_time', 'module_threshold', 'module_dense', 'module_pca',
           'module_scramble', 'module_unsigned', 'module_direct', 'module_modes', 'modules')


def _unit_rows(matrix):
    sizes = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    return matrix.multiply(1./np.where(sizes > 0., sizes, 1.)[:, None]).tocsr()


def _edges(edges, targets):
    rows = {name: i for i, name in enumerate(targets)}
    links = [(a, b, w) for (a, b), w in edges.items() if b in rows]
    regulators = sorted({a for a, b, w in links})
    columns = {name: i for i, name in enumerate(regulators)}
    matrix = csr_matrix(([w for a, b, w in links],
                         ([rows[b] for a, b, w in links], [columns[a] for a, b, w in links])),
                        shape=(len(rows), len(columns)), dtype=np.float64)
    if not np.isfinite(matrix.data).all() or np.any(matrix.data == 0):
        raise ValueError('Require signed, nonzero finite edges')
    return _unit_rows(matrix), regulators


def _graphs(evidence, genes):
    direct, factors = _edges(evidence.transcription, genes)
    if np.any(np.diff(direct.indptr) == 0):
        raise ValueError('A requested gene lacks transcriptional evidence')
    upstream, _ = _edges(evidence.signaling, factors)
    network = _unit_rows(hstack([direct, .5*(direct@upstream)], format='csr'))
    unsigned = _unit_rows(hstack([abs(direct), .5*(abs(direct)@abs(upstream))], format='csr'))
    shuffled = network[np.random.default_rng(1605).permutation(len(genes))]
    return {'modules': network, 'module_scramble': shuffled, 'module_unsigned': unsigned,
            'module_direct': direct}


def _explicit_graph_gap(train, test, x, diffused, peer):
    """Blockwise direct dot products with literal self exclusions and degree sums."""
    def blocks(left, exclude):
        for start in range(0, left.shape[0], 96):
            batch = left[start:start+96]
            dot = (batch@train.T).toarray()
            mass = (abs(batch)@abs(train).T).toarray()
            if exclude:
                i = np.arange(len(dot))
                dot[i, start+i] = mass[i, start+i] = 0.
            yield start, dot, np.maximum(1., mass.sum(1))

    degree = np.concatenate([d for _, _, d in blocks(train, True)])
    gap = 0.
    for left, exclude, expected in ((train, True, diffused), (test, False, peer)):
        for start, dot, mass in blocks(left, exclude):
            norm = np.sqrt(np.outer(mass, degree)) if exclude else mass[:, None]
            reference = (dot/norm)@x
            gap = max(gap, float(np.max(np.abs(reference-expected[start:start+len(dot)]))))
    return gap


def neighborhoods(train, test, x, *, verify=False):
    """Compute XᵀWX and held-gene signed means without forming an all-gene matrix."""
    sums = np.asarray(abs(train).sum(axis=0)).ravel()
    diagonal = np.asarray(train.multiply(train).sum(axis=1)).ravel()
    root = np.sqrt(np.maximum(1., abs(train)@sums-diagonal))
    scaled = x/root[:, None]
    diffused = (train@(train.T@scaled) - diagonal[:, None]*scaled)/root[:, None]
    peer = (test@(train.T@x))/np.maximum(1., abs(test)@sums)[:, None]
    gap = _explicit_graph_gap(train, test, x, diffused, peer) if verify else 0.
    return x.T@diffused, peer, gap


def _source(training, genes):
    if not 1 <= len(training) <= 2:
        raise ValueError('One source program with one or two assays is required')
    observations, times, weights = [], [], []
    for symbols, minutes, values in training:
        mapping = {g: i for i, g in enumerate(symbols)}
        ticks = np.asarray(minutes, dtype=float)
        values = np.asarray(values, dtype=float)
        if (len(mapping) != len(symbols) or not set(genes).issubset(mapping)
                or ticks.ndim != 1 or not ticks.size or not np.isfinite(ticks).all()
                or ticks.min() <= 0 or np.any(np.diff(ticks) <= 0)
                or values.shape != (len(mapping), len(ticks)) or np.isinf(values).any()):
            raise ValueError('Invalid source gene, assay or clock')
        observations.append(values[[mapping[g] for g in genes]])
        times.extend(ticks)
        weights.extend([1./(len(ticks)*len(training))]*len(ticks))
    knots, columns = np.unique(times, return_inverse=True)
    return np.column_stack(observations), knots, columns, np.array(weights)*len(knots)


def _centered(values, train, weights, group):
    """Fit nuisance medians on the opposite gene half, retaining assay-level residuals."""
    centers = np.zeros(values.shape[1])
    scales = []
    for j, column in enumerate(values[train].T):
        finite = column[np.isfinite(column)]
        if finite.size:
            centers[j] = np.median(finite)
            scales.append(np.median(abs(finite-centers[j]))/.67449)
    s = max(.05, float(np.median(scales))) if scales else .05
    valid = np.isfinite(values)
    y = np.where(valid, np.clip(values-centers, -3., 3.), 0.)
    w = weights*valid
    total = w@group
    x = np.divide((w*y)@group, total, out=np.zeros_like(total), where=total > 0.)
    return x, total, y, w, s


def _smoother(knots):
    t = np.r_[0., knots]
    ratio = (t[1:-1]-t[:-2])/(t[2:]-t[:-2])
    eye = np.eye(len(t))
    penalty = eye[1:-1] - (1.-ratio[:, None])*eye[:-2] - ratio[:, None]*eye[2:]
    j = penalty[:, 1:]
    return np.linalg.inv(np.eye(len(knots))+.5*j.T@j)


def _modes(x, graph, smoother):
    covariance = x.T@x
    scale = np.trace(covariance)
    if scale == 0.:
        return covariance[:, :0]
    covariance /= scale
    if graph is not None:
        eigen, vectors = np.linalg.eigh((graph+graph.T)*.5)
        positive = np.maximum(0., eigen)
        if positive.sum() > 1.e-12*scale:
            covariance = .5*(covariance + (vectors*(positive/positive.sum()))@vectors.T)
    smooth = smoother@covariance@smoother.T
    eigen, axes = np.linalg.eigh((smooth+smooth.T)*.5)
    return axes[:, eigen > 1.e-12*eigen[-1]][:, -2:]


def _project(u, columns, y, w, scale, neighbors):
    """Return dense, phase-only and neighbor-aware curves plus a normal-equation check."""
    n, rank = u.shape
    if not rank:
        zero = np.zeros((len(y), n))
        return zero, zero, zero, 0.
    design = u[columns]
    matrix = design.T @ (w[:, :, None]*design)
    matrix += .1*np.eye(rank)
    coefficients = np.linalg.solve(matrix, ((w*y)@design)[:, :, None])[:, :, 0]
    curve = coefficients@u.T
    fit = curve[:, columns]
    residual = fit-y
    gap = np.abs((residual*w)@design+.1*coefficients).max()
    energy = np.sum(w*fit**2, axis=1)
    noise = np.sum(w*residual**2, axis=1)/np.maximum(1., w.sum(axis=1)-rank)
    variance = .5*(scale**2+noise)
    norm = np.sqrt(np.sum(curve**2, axis=1)*(np.sum(neighbors**2, axis=1)+scale**2))
    coherence = np.divide(np.sum(curve*neighbors, axis=1), norm, out=np.zeros_like(norm), where=norm>0)
    if np.max(abs(coherence)) > 1.+1.e-12:
        raise ArithmeticError('Invalid signed agreement')

    def shrink(c):
        penalty = (4.-2.*c)*variance
        fraction = np.maximum(0., 1.-penalty/np.where(energy>0, energy, 1.))
        return curve*np.where(energy>0, fraction, 0.)[:, None]

    return curve, shrink(0.), shrink(coherence), float(gap)


def _interpolate(knots, rows, minutes, observed=None):
    if observed is None:
        grid = np.r_[0., knots]
        index = np.searchsorted(knots, minutes).clip(max=len(knots)-1)
        weight = np.minimum(1., (minutes-grid[index])/(grid[index+1]-grid[index]))
        padded = np.column_stack((np.zeros(len(rows)), rows))
        return (1.-weight)*padded[:, index] + weight*padded[:, index+1]
    return np.vstack([np.interp(minutes, np.r_[0., knots[mask]], np.r_[0., row[mask]])
                      for row, mask in zip(rows, observed, strict=True)])


def predict(evidence, training, genes, minutes, *, checks=None):
    """Return each registered forecast in requested gene-by-minute order."""
    genes = tuple(genes)
    minutes = np.asarray(minutes, dtype=np.float64)
    if (len(genes) < 2 or len(set(genes)) != len(genes) or minutes.ndim != 1
            or not len(minutes) or not np.isfinite(minutes).all() or np.min(minutes) < 0):
        raise ValueError('Require distinct genes and finite nonnegative requested minutes')
    order = np.argsort(genes)
    names = [genes[i] for i in order]
    values, knots, columns, weights = _source(training, names)
    group = np.eye(len(knots))[columns]
    smooth = _smoother(knots)
    graphs = _graphs(evidence, names)
    split = np.random.default_rng(605).permutation(len(names))
    amplitude = .5 if len(training) == 1 else 1.
    outputs = {key: np.full((len(names), len(minutes)), np.nan) for key in METHODS}
    graph_gap = ridge_gap = 0.
    for offset in range(2):
        train, test = split[offset::2], split[1-offset::2]
        x, total, y, w, scale = _centered(values, train, weights, group)
        target = order[test]
        raw = x[test]
        available = total[test] > 0
        filtered = raw*np.maximum(0., 1.-2.*scale**2/np.where(raw == 0., 1., raw**2))
        for name, curve in (('module_time', raw), ('module_threshold', filtered)):
            outputs[name][target] = amplitude*_interpolate(knots, curve, minutes, available)
        for name in (*graphs, 'module_pca'):
            if name == 'module_pca':
                graph, peer = None, np.zeros_like(raw)
            else:
                features = graphs[name]
                graph, peer, gap = neighborhoods(features[train], features[test], x[train],
                                                 verify=checks is not None)
                graph_gap = max(graph_gap, gap)
            axes = _modes(x[train], graph, smooth)
            dense, simple, complete, gap = _project(axes, columns, y[test], w[test], scale, peer)
            ridge_gap = max(ridge_gap, gap)
            outputs[name][target] = amplitude*_interpolate(knots, complete, minutes)
            if name == 'modules':
                outputs['module_dense'][target] = amplitude*_interpolate(knots, dense, minutes)
                outputs['module_modes'][target] = amplitude*_interpolate(knots, simple, minutes)
    if max(graph_gap, ridge_gap) > 1.e-10 or not all(np.isfinite(v).all() for v in outputs.values()):
        raise ArithmeticError('Unverified temporal phase projections')
    if checks is not None:
        checks.update(graph_gap=graph_gap, ridge_gap=ridge_gap, knots=knots.tolist(),
                      scale=amplitude, source_assays=len(training))
    return outputs
