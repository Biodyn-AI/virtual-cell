"""Paired multiclass scoring for the secondary six-bit pattern comparison."""
import numpy as np

from scripts.repeat_external_score import replication
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import order
from scripts.repeat_surface_score import envelope


DIAGNOSTICS = ('factorized', 'independent', 'recombined')


def losses(cdf, codes, rng):
    """Score one participant's categorical probabilities in registered field order."""
    if (cdf.ndim != 3 or cdf.shape[1:] != (768, 64) or len(cdf) < 2 or cdf.dtype.kind != 'f'
            or not (cdf.min() >= 0 and cdf.max() <= 1)
            or not np.allclose(cdf.sum(-1, dtype=float), 1., atol=1e-5, rtol=0.)
            or codes.shape != (768,) or codes.dtype.kind not in 'ui'
            or codes.min() < 0 or codes.max() >= 64):
        raise ValueError('Expected normalized 64-class probabilities and aligned six-bit outcomes')
    prob = cdf.astype(float, copy=False)
    cells = np.arange(len(codes))
    log = -np.log(.999 * prob[:, cells, codes] + .001 / 64).mean(1)
    # Brier sums over classes. The Gram product averages only over cells.
    error = prob.copy()
    error[:, cells, codes] -= 1
    matrix = error.reshape(len(prob), -1)
    gram = matrix @ matrix.T / len(codes)
    singles = gram.diagonal()
    left, right = np.triu_indices(len(prob) - 1, 1)
    pairs = (singles[left] + singles[right] + 2 * gram[left, right]) / 4
    # For every possible code, the one-hot target adds 1 - 2 p(code).
    per_code = np.square(prob[-1]).sum(1, keepdims=True) + 1 - 2 * prob[-1]
    assigned = rng.permuted(np.broadcast_to(codes, (1000, len(codes))), axis=1)
    shuffles = per_code[cells, assigned].mean(1)
    return np.r_[singles[:-1], pairs, singles[-1]], log, shuffles


def measure(names, donors, batches, iterator, draws=65536):
    """Reselect the strongest competing forecast on each paired participant draw."""
    names, donors, batches = list(names), list(donors), list(batches)
    groups = sorted(set(batches))
    if (not set(DIAGNOSTICS) <= set(names[:-1]) or len(set(names)) != len(names)
            or any(not isinstance(k, str) or not k.strip() or '+' in k or k.startswith(('25:', '75:'))
                   for k in names)):
        raise ValueError('Missing diagnostics or invalid method names')
    if len(donors) != len(batches) or len(set(donors)) != len(donors) or len(groups) < 2:
        raise ValueError('Need distinct participants and at least two recorded batches')
    rng = np.random.default_rng(20261215221)
    rows = []
    for _, (cdf, codes) in zip(donors, iterator, strict=True):
        if len(cdf) != len(names):
            raise ValueError('Forecast count differs from registered methods')
        rows.append(losses(cdf, codes, rng))
    raw, logs, shuffles = map(np.stack, zip(*rows))
    methods, scores = extend(names, raw)
    methods[-1] = names[-1]
    singles = np.c_[scores[:, :len(names)-1], scores[:, -1]]

    def compare(matrix, labels, detailed=False):
        with np.errstate(divide='ignore', invalid='ignore'):
            stats = envelope(matrix, labels, len(labels)-1, draws, seed=221, detailed=detailed,
                             alpha=.05/(221*222), two_sites=True)
        if stats['rival_loss'] == 0:
            stats['percent'] = None
        return stats

    primary = compare(scores, methods, True)
    grouped = [scores[np.asarray(batches) == k] for k in groups]
    batch = compare(np.stack([g.mean(0) for g in grouped]), methods)
    batch.update(batches=groups, sizes=[len(g) for g in grouped], unit='batch', caution='very few batches')
    assignment = compare(np.c_[shuffles.mean(1), scores[:, -1]], ['random', names[-1]])
    # Numerical ties count against evidence for cell-specific prediction.
    ties_or_better = shuffles.mean(0) <= scores[:, -1].mean() + 1e-12
    assignment['permutation_p'] = float((1 + ties_or_better.sum()) / (1 + shuffles.shape[1]))
    diagnostics = {k: compare(singles[:, [names.index(k), -1]], [k, names[-1]]) for k in DIAGNOSTICS}
    return dict(donors=donors, pools=batches, methods=methods, scores=scores.tolist(),
                log_scores=logs.tolist(), shuffle_scores=shuffles.tolist(),
                primary=primary, batch=batch, unweighted=compare(raw, order(names)),
                single=compare(singles, names), log_singles=compare(logs, names),
                assignment=assignment, **diagnostics,
                replication_eligible=replication(len(donors), len(groups), primary, assignment),
                serial_passes=primary['serial_bootstrap_lower'] > 0)
