"""Nested selection of how closely each antibody should follow the shared fit."""
import numpy as np


PENALTIES = (0., 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, np.inf)


def _path(gram):
    """Solve each equality-constrained ridge regression around a common center."""
    size = gram.shape[-1]
    eye = np.eye(size)
    ones = np.ones(size)
    common = np.linalg.solve(gram.mean(0)+1e-6*eye, ones)
    common /= common.sum()
    path = []
    for penalty in PENALTIES[:-1]:
        weights = []
        for marker in gram:
            # One solve gives both the unconstrained solution and the direction
            # that enforces sum(w) = 1 without altering any other stationarity condition.
            cost = marker+(1e-6+penalty)*eye
            w, direction = np.linalg.solve(cost, np.column_stack([penalty*common, ones])).T
            weights.append(w + (1.-w.sum())*direction/direction.sum())
        path.append(weights)
    path.append([common]*len(gram))
    return np.array(path)


def _choose(losses):
    """Favor greater shrinkage on an exact validation tie."""
    return len(PENALTIES)-1-np.argmin(losses[::-1], axis=0)


def fit(history, receiving):
    """Exclude the receiving cohort from every inner and final fit."""
    if receiving not in history or len(history) < 3:
        raise ValueError('Specify a receiving cohort and at least two training cohorts')
    source = np.stack([g for k, g in history.items() if k != receiving])
    if source.shape[1:] != (6, 68, 68) or not np.isfinite(source).all():
        raise ValueError('Require six finite 68-input residual matrices per training cohort')
    scores = []
    for j, validation in enumerate(source):
        candidates = _path(np.delete(source, j, axis=0).mean(0))
        scores.append(np.einsum('tmi,mij,tmj->tm', candidates, validation, candidates))
    scores = np.stack(scores)
    path = _path(source.mean(0))
    per_marker = _choose(scores.mean(0))
    shared = _choose(scores.mean((0, 2)))
    return dict(independent_markers=path[0],
                individual_penalties=path[per_marker, np.arange(6)],
                shrinkage=path[shared]), scores
