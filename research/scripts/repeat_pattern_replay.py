"""Recompute the pattern study from probabilities and replay all paired comparisons."""
from itertools import combinations

import numpy as np

from scripts.repeat_external_replay import decisions, grouped, verify


CONTROLS = ('independent', 'factorized', 'recombined')


def donor(cdf, codes, rng):
    """Reconstruct multiclass scores independently of the original loss routine."""
    if (cdf.ndim != 3 or cdf.shape[1:] != (768, 64) or cdf.dtype.kind != 'f'
            or codes.shape != (768,) or codes.dtype.kind not in 'ui'
            or not (codes.min() >= 0 and codes.max() < 64)):
        raise ValueError('Different cell or pattern dimensions')
    prob = cdf.astype(float, copy=False)
    if not (prob.min() >= 0 and prob.max() <= 1 and np.abs(prob.sum(2)-1).max() <= 1e-5):
        raise ValueError('Invalid pattern probabilities')
    cells = np.arange(len(codes))
    selected = prob[:, cells, codes]
    log = np.log(64) - np.log(.999*64*selected + .001).mean(1)
    # Expand ||p||² + 1 - 2 p(code) using forecast products alone, without
    # the scorer's error matrix or interpolation from stored midpoint scores.
    flat = prob.reshape(len(prob), -1)
    products = flat @ flat.T / len(codes)
    norms = products.diagonal()
    match = selected.mean(1)
    single = norms + 1 - 2 * match
    a, b = np.triu_indices(len(prob)-1, 1)
    blocks = []
    for w in (.5, .25, .75):
        size = w*w*norms[a] + (1-w)**2*norms[b] + 2*w*(1-w)*products[a, b]
        blocks.append(size + 1 - 2*(w*match[a] + (1-w)*match[b]))
    assigned = np.stack([rng.permutation(codes) for _ in range(1000)])
    shuffles = norms[-1] + 1 - 2 * prob[-1, cells, assigned].mean(1)
    return np.concatenate([single[:-1], *blocks, single[-1:]]), log, shuffles


def replay(names, donors, batches, iterator, saved, draws=65536):
    """Check all donor losses before using stored rounding to resolve exact ties."""
    names, donors, batches = list(names), list(donors), list(batches)
    labels = sorted(set(batches))
    if (not set(CONTROLS) <= set(names[:-1]) or len(set(names)) != len(names)
            or any(not isinstance(k, str) or not k.strip() or '+' in k or k.startswith(('25:', '75:'))
                   for k in names)):
        raise ValueError('Different diagnostic or participant forecast names')
    pairs = [a + '+' + b for a, b in combinations(names[:-1], 2)]
    base = names[:-1] + pairs + names[-1:]
    methods = base[:-1] + [tag + k for tag in ('25:', '75:') for k in pairs] + names[-1:]
    if (len(labels) < 2 or len(donors) != len(batches) or len(set(donors)) != len(donors)
            or saved['pools'] != batches or saved['donors'] != donors or saved['methods'] != methods):
        raise ValueError('Incorrect roster, batch or method order')
    groups = dict(batches=labels, sizes=[batches.count(k) for k in labels],
                  unit='batch', caution='very few batches')
    if any(saved['batch'][k] != v for k, v in groups.items()):
        raise ValueError('Incorrect batch grouping')

    rng = np.random.default_rng(20261215221)
    rows = []
    for _, (cdf, codes) in zip(donors, iterator, strict=True):
        if len(cdf) != len(names):
            raise ValueError('Missing participant forecasts')
        rows.append(donor(cdf, codes, rng))
    brier, logs, shuffles = map(np.stack, zip(*rows, strict=True))
    residual = {}
    for key, actual in [('scores', brier), ('log_scores', logs), ('shuffle_scores', shuffles)]:
        stored = np.asarray(saved[key])
        if stored.shape != actual.shape or not np.allclose(stored, actual, rtol=0., atol=2e-11):
            raise ValueError(f'Incorrect participant losses in {key}')
        residual[key] = float(np.abs(stored - actual).max())
    # Compare independently before retaining reported rounding for duplicate rivals.
    p = float((1 + (shuffles.mean(0) <= brier[:, -1].mean()+1e-12).sum()) / 1001)
    if saved['assignment']['permutation_p'] != p:
        raise ValueError('Incorrect assignment probability')
    scores = np.asarray(saved['scores'])
    singles = np.column_stack((scores[:, :len(names)-1], scores[:, -1]))
    equal = np.column_stack((scores[:, :len(base)-1], scores[:, -1]))
    assigned = np.column_stack((np.mean(saved['shuffle_scores'], axis=1), scores[:, -1]))
    fields = dict(primary=(scores, methods), batch=(grouped(scores, batches), methods),
                  unweighted=(equal, base), single=(singles, names),
                  log_singles=(np.asarray(saved['log_scores']), names),
                  assignment=(assigned, ['random', names[-1]]))
    for k in CONTROLS:
        fields[k] = (singles[:, [names.index(k), -1]], [k, names[-1]])
    checks = {k: verify(*panel, saved[k], draws, 221, detailed=k == 'primary')
              for k, panel in fields.items()}
    checks['batch'].update(groups)
    checks['assignment']['permutation_p'] = p
    eligible, serial = decisions(checks['primary'], checks['assignment'], len(donors), len(labels))
    if saved['replication_eligible'] is not eligible or saved['serial_passes'] is not serial:
        raise ValueError('Incorrect laboratory decision')
    return dict(**checks, max_absolute_deltas=residual, replication_eligible=eligible, serial_passes=serial)
