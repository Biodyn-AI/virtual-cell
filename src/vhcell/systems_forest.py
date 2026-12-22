"""Cross-gene error learning from completed EGF studies in other laboratories.

No file readers or saved fit state. The caller must enforce lab separation.
"""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesRegressor


def _basis(half, times):
    """Unit-height responses to synthesis pulses, then first-order decay."""
    start = np.array([0., 30., 90.])
    width = np.array([30., 60., 120.])
    rate = np.log(2.) / half[:, None, None]
    age = times[:, None] - start
    rise = np.expm1(-rate * np.clip(age, 0., width)) / np.expm1(-rate * width)
    return rise * np.exp(-rate * np.maximum(age - width, 0.))


def _support(half, elapsed, measured, weights, minutes):
    """Literal leave-one-observation-out fits. Missing slots have zero weight."""
    design = _basis(half, elapsed)
    availability = np.isfinite(measured) * weights
    observations = np.where(np.isfinite(measured), np.clip(measured, -3., 3.), 0.)

    def features(kept, basis, times):
        transposed = (kept[:, :, None] * design).transpose(0, 2, 1)
        inverse = np.linalg.inv(np.eye(3) + transposed @ design)
        beta = inverse @ (transposed @ observations[:, :, None])
        prediction = basis @ beta
        leverage = np.sum((basis @ inverse) * basis, axis=2, keepdims=True)
        amplitudes = beta.transpose(0, 2, 1)
        return np.concatenate((
            np.broadcast_to(amplitudes, basis.shape),
            np.broadcast_to(np.linalg.norm(amplitudes, axis=2, keepdims=True), prediction.shape),
            basis, prediction, np.abs(prediction), np.broadcast_to(times[:, None], prediction.shape),
            leverage), axis=2)

    held = np.empty((*measured.shape, 11))
    for j in range(len(elapsed)):
        kept = availability.copy()
        kept[:, j] = 0.
        held[:, j:j+1] = features(kept, design[:, j:j+1], elapsed[j:j+1])
    return held, features(availability, _basis(half, minutes), minutes)


def _paths(evidence, genes):
    """Signed and absolute network propagation from ERK and AKT through TFs."""
    kinases = ('MAPK1', 'MAPK3', 'AKT1', 'AKT2')
    nodes = set(kinases) | {source for source, _ in evidence.transcription}
    nodes.update(gene for edge in evidence.signaling for gene in edge)
    index = {name: i for i, name in enumerate(sorted(nodes))}

    def transition(edges, destinations):
        row, col, values = [], [], []
        for (src, dst), value in edges.items():
            if dst in destinations:
                row.append(destinations[dst])
                col.append(index[src])
                values.append(value)
        matrix = csr_matrix((values, (row, col)), shape=(len(destinations), len(index)), dtype=float)
        mass = np.asarray(abs(matrix).sum(axis=1)).ravel()
        matrix.data /= np.repeat(np.where(mass > 0, mass, 1.), np.diff(matrix.indptr))
        return matrix

    signal = transition(evidence.signaling, index)
    regulation = transition(evidence.transcription, {name:i for i,name in enumerate(genes)})
    paths = np.zeros((len(genes), 4, 2, 2))
    for column, (hop, last) in enumerate(((signal, regulation), (abs(signal), abs(regulation)))):
        drive = np.zeros((len(index), 2))
        for i, name in enumerate(kinases):
            drive[index[name], i//2] = 1.
        for depth in range(4):
            paths[:, depth, :, column] = last @ drive
            drive = hop @ drive
    return paths


def _biology(evidence, genes, half, minutes, native):
    def aligned(field, default):
        return np.array([field.get(g, default) for g in genes], dtype=float)

    indices = {name:i for i,name in enumerate(genes)}
    edges = np.zeros((len(genes), 6))
    for (_, target), weight in evidence.transcription.items():
        if target in indices:
            # Positive and negative counts for unit and fractional TF edges.
            i = indices[target]
            edges[i, 2*int(abs(weight)<1.) + int(weight < 0)] += 1.
            edges[i, 4] += weight
            edges[i, 5] += abs(weight)
    static = np.column_stack((
        np.log(half), np.log(aligned(evidence.protein_minutes, 1440.)),
        np.minimum(120., 2. + aligned(evidence.spans, 16000.) / 2000.),
        np.log1p(aligned(evidence.demand, 0.)), edges, _paths(evidence, genes).reshape(len(genes), -1)))

    labels = _symbols(native['genes'])
    columns = {name:i for i,name in enumerate(labels)}
    times = np.asarray(native['minutes'], dtype=float)
    if (times.ndim != 1 or len(times)==0 or not np.isfinite(times).all() or times[0] != 0
            or np.any(np.diff(times) <= 0.) or not set(genes).issubset(columns)):
        raise ValueError('Require a unique native clock from zero and all requested symbols')
    cols = [columns[g] for g in genes]
    # Hold the last generated state, never interpolate using future states.
    rows = np.searchsorted(times, np.stack((minutes, minutes/2.), axis=1), side='right') - 1
    dynamic = []
    for field in ('rna', 'precursor', 'protein'):
        states = np.asarray(native[field], dtype=float)
        if states.shape != (len(times), len(labels)):
            raise ValueError('Native matrices must be time by gene')
        dynamic.append(states[rows[None], np.asarray(cols)[:, None, None]])
    features = np.concatenate((np.broadcast_to(static[:, None], (len(genes), len(minutes), static.shape[1])),
                               *dynamic), axis=2)
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite biological feature')
    return features


def _symbols(values):
    labels = np.asarray(values)
    if (labels.ndim != 1 or not len(labels) or not all(isinstance(s, str) and s for s in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError('Require unique nonempty gene symbols')
    return labels


def _align(training, genes):
    blocks, clocks, weights = [], [], []
    if len(training) not in (1, 2):
        raise ValueError('One or two source assays required')
    for symbols, times, values in training:
        names = _symbols(symbols)
        times = np.asarray(times, dtype=float)
        values = np.asarray(values, dtype=float)
        if (times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(times<=0.)
                or len(np.unique(times))!=len(times) or values.shape!=(len(names), len(times))
                or np.isinf(values).any()):
            raise ValueError('Invalid source assay')
        index = {g:i for i,g in enumerate(names)}
        block = np.full((len(genes),len(times)), np.nan)
        for i,g in enumerate(genes):
            if g in index:
                block[i] = values[index[g]]
        blocks.append(block)
        clocks.append(times)
        weights.append(np.full(len(times), 4./(len(times)*len(training))))
    return np.concatenate(blocks, axis=1), np.concatenate(clocks), np.concatenate(weights)


def predict(evidence, training, genes, minutes, native, *, biological=True):
    """Return log2 RNA changes, ordered by requested gene then requested time.

    Supply only external assays as (symbols, positive_minutes, log2fc) with
    values indexed by gene then time and NaN for missing measurements.
    The matched control ignores the evidence and native arguments entirely.
    """
    genes = _symbols(genes)
    minutes = np.asarray(minutes, dtype=float)
    if minutes.ndim != 1 or not len(minutes) or not np.isfinite(minutes).all() or np.any(minutes < 0):
        raise ValueError('Invalid query clock')
    order = np.argsort(genes)
    genes = genes[order]
    measured, elapsed, weights = _align(training, genes)
    half = np.full(len(genes), 240.)
    if biological:
        half[:] = [evidence.rna_minutes.get(g, 240.) for g in genes]
        if not np.isfinite(half).all() or np.any(half<=0.):
            raise ValueError('Invalid RNA half-time')
    source, query = _support(half, elapsed, measured, weights, minutes)
    if biological:
        bio = _biology(evidence, genes, half, np.concatenate((elapsed, minutes)), native)
        source = np.concatenate((source, bio[:, :len(elapsed)]), axis=2)
        query = np.concatenate((query, bio[:, len(elapsed):]), axis=2)
    # Column seven is the fitted response under the corresponding exclusion.
    residual = np.clip(measured, -3., 3.) - source[:, :, 7]
    prediction = query[:, :, 7].copy()
    for fold in (0, 1):
        evaluate = np.arange(len(genes)) % 2 == fold
        fit = (~evaluate[:, None]) & np.isfinite(measured)
        if fit.sum() < 96 or not evaluate.any():
            continue
        model = ExtraTreesRegressor(n_estimators=40, max_depth=10, min_samples_leaf=48,
                                    max_features=.60, bootstrap=False, random_state=599+fold, n_jobs=1)
        model.fit(source[fit], np.clip(residual[fit], -.75, .75),
                  sample_weight=np.broadcast_to(weights, measured.shape)[fit])
        corrections = model.predict(query[evaluate].reshape(-1,query.shape[2]))
        prediction[evaluate] += .5 * corrections.reshape(-1,len(minutes))
    prediction[:, minutes==0.] = 0.
    return np.clip(prediction[np.argsort(order)], -3., 3.)
