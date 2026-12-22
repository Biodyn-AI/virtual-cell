"""Select the highest tenth of cells, sharing boundary ties exactly."""
import numpy as np


def tail(cdf):
    """Estimate top-tenth membership using the mean predicted count distribution."""
    cdf = np.asarray(cdf, dtype=float)
    if (cdf.ndim != 3 or cdf.shape[1:] != (6, 64) or len(cdf) < 2
            or not (cdf.min() >= 0 and cdf.max() <= 1) or np.diff(cdf).min() < -1e-5):
        raise ValueError('Require ordered query CDFs with 64 cutpoints per marker')
    mass = np.diff(np.maximum.accumulate(cdf, axis=-1), axis=-1, prepend=0., append=1.)
    # The first bin carries any unresolved upper tail of the count grid.
    descending = mass[..., ::-1]
    pool = descending.mean(0)
    above = pool.cumsum(1)-pool
    weight = np.divide(.1-above, pool, out=np.zeros_like(pool), where=pool>0).clip(0, 1)
    probabilities = (descending*weight).sum(-1)
    if not np.allclose(probabilities.mean(0), .1, rtol=0., atol=1e-12):
        raise ArithmeticError('Predicted mass does not match the review budget')
    return probabilities.clip(0, 1)


def membership(values):
    """For each row mark one tenth of the cells along the last axis."""
    n = values.shape[-1]
    boundary = 9*n//10
    threshold = np.partition(values, boundary, axis=-1)[..., boundary, None]
    higher = values > threshold
    tied = values == threshold
    share = (n/10-higher.sum(-1, keepdims=True))/tied.sum(-1, keepdims=True)
    if not (share.min() >= 0 and share.max() <= 1):
        raise ArithmeticError('Invalid cutoff')
    return higher + tied*share


def _sorted(matrix):
    n = matrix.shape[-1]
    threshold = np.sort(matrix, axis=-1)[..., -(n//10+1), None]
    greater = matrix > threshold
    tied = matrix == threshold
    return np.where(greater, 1., tied*((n-10*greater.sum(-1, keepdims=True)) /
                                      (10*tied.sum(-1, keepdims=True))))


def compare(bank, y):
    """Compare every individual and three mixtures per pair, excluding the last nominee."""
    names = list(bank)
    p = np.stack(list(bank.values())).astype(float, copy=False)
    if (len(p) < 3 or y.ndim != 2 or y.shape[1] != 6 or p.shape[1:] != y.shape or len(y) < 2
            or not (p.min() >= 0 and p.max() <= 1) or y.dtype.kind not in 'ui' or y.min() < 0):
        raise ValueError('Expected aligned predictions and raw counts')
    budget = len(y)/10
    truth = membership(y.T)
    selected = membership(p.transpose(0, 2, 1))
    np.testing.assert_allclose(truth, _sorted(y.T), atol=1e-12, rtol=0.)
    np.testing.assert_allclose(selected, _sorted(p.transpose(0, 2, 1)), atol=1e-12, rtol=0.)
    single = 1-(selected*truth).sum(-1).T/budget
    left, right = np.triu_indices(len(names)-1, 1)
    labels = names[:-1]
    output = [single[:, :-1]]
    for tag, w in (('', .5), ('25:', .25), ('75:', .75)):
        labels.extend(tag+names[i]+'+'+names[j] for i,j in zip(left, right))
        loss = np.empty((6, len(left)))
        for j in range(6):
            scores = np.ascontiguousarray(p[:, :, j])
            for start in range(0, len(left), 256):
                span = slice(start, start+256)
                mix = w*scores[left[span]]+(1-w)*scores[right[span]]
                pick = membership(mix)
                overlap = pick @ truth[j]
                # Count the missed true mass separately for every mixture.
                missed = np.einsum('ij,j->i', 1-pick, truth[j])
                if (np.max(abs(pick.sum(1)-budget)) > 1e-10
                        or np.max(abs(overlap+missed-budget)) > 1e-10):
                    raise ArithmeticError('Different cell or hit totals')
                loss[j, span] = 1-overlap/budget
        output.append(loss)
    labels.append(names[-1])
    return labels, np.column_stack([*output, single[:, -1]]), selected[-1].T, truth.T
