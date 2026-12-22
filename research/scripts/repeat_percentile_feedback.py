"""Learn directions of rank error from participant-held reference forecasts."""
import numpy as np

from scripts.repeat_percentile_score import percentile


def blocks(counts, control, matched):
    """Use one ranking group at a time, excluding comparisons with the cell itself."""
    n = len(counts)
    if (n < 2 or counts.shape != (n, 6) or any(t.shape != counts.shape or
            not (t.min() >= 0 and t.max() <= 1) for t in (control, matched))):
        raise ValueError('Require at least two rows and two aligned forecast matrices')
    scale = n/(n-1)
    visible = (percentile(counts)-.5)*scale
    level = (.5*(control+matched)-.5)*scale
    difference = (matched-control)*scale
    products = (visible[:, :, None]*level[:, None, :]).reshape(n, 36)
    groups = [visible, np.log1p(counts.astype(float)), level, difference, products, level**2]
    # Scale floors keep measurements with very little spread from dominating.
    return [(g-g.mean(0))/g.std(0).clip(floor) for g, floor in zip(
        groups, [.10, .15, .08, .02, .02, .02], strict=True)]


def peer_maps(x, y):
    """Return one local ridge map and one fit on the remaining people for each person."""
    if (x.ndim != 3 or len(x) < 2 or x.shape[1] != 128 or y.shape != (len(x), 128, 6)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Require 128 aligned rows for each of at least two people')
    transpose = x.swapaxes(1, 2)
    gram = transpose @ x + .25*128*np.eye(x.shape[-1])
    rhs = transpose @ y
    local = np.linalg.solve(gram, rhs)
    # The per-person penalty adds with the rows, including after deleting a person.
    others = np.linalg.solve(gram.sum(0)-gram, rhs.sum(0)-rhs)
    return local, others


def feedback(counts, held, queries, *, shuffle=None):
    """Build twelve correction directions without using any query outcomes."""
    n = len(counts)
    if (counts.shape != (n, 128, 6) or held.shape != (n, 4, 128, 6) or len(queries) != n
            or not (held.min() >= 0 and held.max() <= 1)):
        raise ValueError('Expect the four rotations for each person in the same order')
    rng = np.random.default_rng(shuffle) if shuffle is not None else None
    references, errors = [], []
    for x, (control, _, matched, truth) in zip(counts, held, strict=True):
        residual = (truth-.5*(control+matched))*(32/31)
        groups = []
        for start in range(0, 128, 32):
            rows = slice(start, start+32)
            groups.append(blocks(x[rows], control[rows], matched[rows]))
            if rng is not None:
                residual[rows] = rng.permutation(residual[rows])
        errors.append(residual)
        references.append([np.vstack(g) for g in zip(*groups, strict=True)])
    measured = np.stack(errors)
    query_features = [blocks(*args) for args in queries]
    changes = [[] for _ in queries]
    for j, group in enumerate(zip(*references, strict=True)):
        local, others = peer_maps(np.stack(group), measured)
        for i, features in enumerate(query_features):
            # Restore the contribution of the self-tie for the query group.
            z = features[j] * ((len(features[j])-1)/len(features[j]))
            changes[i].extend((z @ local[i], z @ others[i]))
    return [np.stack(parts, axis=2) for parts in changes]
