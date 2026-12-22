"""Fit effective transcription-factor drives from other laboratories' RNA curves."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg


TF_PENALTY = .5
GENE_PENALTY = 2.


def _minutes(values):
    times = np.asarray(values, dtype=np.float64)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or times.min() < 0:
        raise ValueError('Require a nonempty vector of finite nonnegative minutes')
    return times


def _symbols(values):
    names = tuple(values)
    if (isinstance(values, str) or not names or not all(isinstance(s, str) and s for s in names)
            or len(names) != len(set(names))):
        raise ValueError('Require unique nonempty gene symbols')
    return names


def _observations(training, targets):
    """Pool only sufficient statistics, leaving missing gene-time pairs at zero weight."""
    if len(training) not in (1, 2):
        raise ValueError('Expected one or two source assays')
    assays = []
    for symbols, minutes, curves in training:
        index = {name: i for i, name in enumerate(_symbols(symbols))}
        times = _minutes(minutes)
        values = np.asarray(curves, dtype=np.float64)
        if (len(np.unique(times)) != len(times) or values.shape != (len(index), len(times))
                or not set(targets).issubset(index) or np.isinf(values).any()):
            raise ValueError('Check gene symbols, source clocks and missing-value coding')
        aligned = values[[index[g] for g in targets]]
        keep = (times > 0) & np.isfinite(aligned).any(axis=0)
        if not keep.any():
            raise ValueError('Source assay has no positive time with a finite observation')
        assays.append((times[keep], aligned[:, keep]))
    knots = np.unique(np.concatenate([t for t, _ in assays]))
    weights = np.zeros((len(targets), len(knots)))
    weighted_values = np.zeros_like(weights)
    for times, values in assays:
        columns = np.searchsorted(knots, times)
        scale = len(knots)/(len(training)*len(times))
        observed = np.isfinite(values)
        weights[:, columns] += scale*observed
        weighted_values[:, columns] += scale*np.where(observed, values, 0.)
    return knots, weights, weighted_values


def _regulation(edges, targets, shuffled, coupled):
    row = {name: i for i, name in enumerate(targets)}
    links = [(a, b, w) for (a, b), w in edges.items() if b in row]
    regulators = tuple(sorted({a for a, _, _ in links}))
    col = {name: i for i, name in enumerate(regulators)}
    matrix = csr_matrix(([w for _, _, w in links],
                         ([row[b] for _, b, _ in links], [col[a] for a, _, _ in links])),
                        shape=(len(targets), len(regulators)), dtype=np.float64)
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError('Each target needs signed transcriptional evidence')
    matrix.data /= np.repeat(norms, np.diff(matrix.indptr))
    if not coupled:
        matrix = csr_matrix(matrix.shape, dtype=np.float64)
    elif shuffled:
        matrix = matrix[np.random.default_rng(598).permutation(len(targets))]
    return regulators, matrix


def _response(rates, knots, minutes):
    """Exact response of each first-order RNA clock to each source-interval pulse."""
    stop = knots[None, :]
    start = np.r_[0., knots[:-1]][None, :]
    times = np.minimum(minutes[:, None], knots[-1])
    duration = np.maximum(0., np.minimum(times, stop)-start)
    age = np.maximum(0., times-stop)
    k = rates[:, None, None]
    return -np.expm1(-k*duration)*np.exp(-k*age)


def _apply(blocks, rows):
    return np.einsum('gij,gj->gi', blocks, rows)


def _solve(regulation, gram, rhs):
    """Eliminate private drives before solving for the shared time curves."""
    width = rhs.shape[1]
    identity = np.eye(width)
    # For a given shared drive u, the optimal private drive is offset - gain @ u.
    solved = np.linalg.solve(gram + GENE_PENALTY*identity,
                             np.concatenate((gram, rhs[:, :, None]), axis=2))
    gain, offset = solved[:, :, :-1], solved[:, :, -1]
    transpose = regulation.T.tocsr()
    reduced_rhs = GENE_PENALTY*(transpose @ offset)
    size = reduced_rhs.size
    iterations = 0

    def product(vector):
        factors = vector.reshape(reduced_rhs.shape)
        effect = _apply(gain, regulation @ factors)
        return (TF_PENALTY*factors + GENE_PENALTY*(transpose @ effect)).ravel()

    def count_step(_):
        nonlocal iterations
        iterations += 1

    factors = np.zeros_like(reduced_rhs)
    if reduced_rhs.any():
        # Exact diagonal blocks retain dependence between intervals for a given TF.
        blocks = transpose.multiply(transpose) @ gain.reshape(len(gain), -1)
        blocks = GENE_PENALTY*blocks.reshape(-1, width, width) + TF_PENALTY*identity
        inverse = np.linalg.solve(blocks, np.broadcast_to(identity, blocks.shape))

        def precondition(vector):
            return _apply(inverse, vector.reshape(reduced_rhs.shape)).ravel()

        normal = LinearOperator((size, size), matvec=product, dtype=np.float64)
        pre = LinearOperator((size, size), matvec=precondition, dtype=np.float64)
        vector, status = cg(normal, reduced_rhs.ravel(), M=pre, rtol=2.e-11, atol=0.,
                            maxiter=1500, callback=count_step)
        if status != 0:
            raise ArithmeticError(f'Transcriptional inverse solve returned status {status}')
        factors = vector.reshape(reduced_rhs.shape)

    shared = regulation @ factors
    private = offset - _apply(gain, shared)
    # Check the two original equation families, not just the reduced solve.
    error = _apply(gram, shared+private) - rhs
    joint = np.hypot(np.linalg.norm(transpose @ error + TF_PENALTY*factors),
                     np.linalg.norm(error + GENE_PENALTY*private))
    scale = np.hypot(np.linalg.norm(transpose @ rhs), np.linalg.norm(rhs))
    relative = float(joint/max(1., scale))
    if not relative < 1.e-8:
        raise ArithmeticError('Unverified full transcriptional normal equations')
    return factors, private, shared+private, iterations, relative


@dataclass(frozen=True)
class InverseFit:
    """Gene and regulator coefficients use lexical order. Predictions restore input order."""
    genes: tuple
    regulators: tuple
    knots: np.ndarray
    tf_drives: np.ndarray
    residual_drives: np.ndarray
    total_drives: np.ndarray
    rates: np.ndarray
    scales: np.ndarray
    output_order: np.ndarray
    iterations: int
    relative_residual: float

    def predict(self, minutes):
        h = _response(self.rates, self.knots, _minutes(minutes))
        curves = _apply(h, self.total_drives) / self.scales[:, None]
        if not np.isfinite(curves).all():
            raise ArithmeticError('Nonfinite RNA projection')
        return curves[self.output_order]


def fit(evidence, training, genes, *, shuffled=False, coupled=True):
    """Infer effective drives from (symbols, minutes, log2fc) source assays only."""
    requested = _symbols(genes)
    targets = tuple(sorted(requested))
    knots, weight, observed = _observations(training, targets)
    regulators, regulation = _regulation(evidence.transcription, targets, shuffled, coupled)
    half = np.array([evidence.rna_minutes.get(g, 240.) for g in targets], dtype=float)
    if not np.isfinite(half).all() or np.any(half <= 0.):
        raise ValueError('Require positive finite RNA half-times in minutes')
    rates = np.log(2.)/half
    design = _response(rates, knots, knots)
    scales = np.sqrt(np.sum(design**2, axis=(1, 2))/len(knots))
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('Time response has no resolved scale')
    design /= scales[:, None, None]
    transpose = design.swapaxes(1, 2)
    gram = transpose @ (weight[:, :, None]*design)
    rhs = _apply(transpose, observed)
    factors, private, total, steps, residual = _solve(regulation, gram, rhs)
    order = {g: i for i, g in enumerate(targets)}
    return InverseFit(targets, regulators, knots, factors, private, total, rates, scales,
                      np.array([order[g] for g in requested]), steps, residual)


def predict(evidence, training, genes, minutes, *, shuffled=False, coupled=True):
    """Return float64 log2 RNA changes in requested gene and minute order."""
    model = fit(evidence, training, genes, shuffled=shuffled, coupled=coupled)
    return model.predict(minutes)
