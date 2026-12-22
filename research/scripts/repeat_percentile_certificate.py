"""Check primal and dual bounds on the observed worst-site loss ratio."""
import numpy as np


def verify(gram, baseline, report, *, by_marker):
    """Check all simplex constraints and minimize the supporting plane at its vertices."""
    weights = np.asarray(report['weights'])
    dual = np.asarray(report['dual'])
    sites, markers, width, _ = gram.shape
    if (weights.shape != (markers, width) or dual.shape != (sites,)
            or baseline.shape != (sites,) or np.min(baseline) <= 0
            or not np.isfinite(gram).all() or not np.isfinite(baseline).all()
            or np.min(np.linalg.eigvalsh(gram)) < -1e-12
            or not np.allclose(gram, gram.swapaxes(-1,-2), atol=1e-12, rtol=0.)):
        raise ValueError('Invalid quadratic loss or certificate dimensions')
    for simplex in (weights, dual):
        if (not np.isfinite(simplex).all() or simplex.min() < -1e-12
                or not np.allclose(simplex.sum(-1), 1., atol=1e-12, rtol=0.)):
            raise ValueError('Infeasible weights')
    if not by_marker and not np.allclose(weights, weights[0], atol=1e-12, rtol=0.):
        raise ValueError('Expected common marker weights')
    ratio = []
    support = np.zeros_like(weights, dtype=float)
    for s, blocks in enumerate(gram):
        loss = 0.
        for j, matrix in enumerate(blocks):
            cross = matrix @ weights[j] / (markers * baseline[s])
            loss += weights[j] @ cross
            support[j] += 2*dual[s]*cross
        ratio.append(loss)
    # Homogeneous quadratics have tangent intercept equal to minus the loss.
    lower = -dual @ ratio
    lower += support.min(1).sum() if by_marker else support.sum(0).min()
    upper = max(ratio)
    for key, value in [('ratios', ratio), ('upper', upper), ('lower', lower)]:
        if (np.shape(report[key]) != np.shape(value)
                or not np.allclose(report[key], value, atol=1e-10, rtol=0.)):
            raise ValueError('Inconsistent '+key)
    if upper < lower-1e-10:
        raise ValueError('Reversed bounds')
    return max(upper-lower, 0.)
