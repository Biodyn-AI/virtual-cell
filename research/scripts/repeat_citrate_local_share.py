"""Tune the acetyl share adjustment without the receiving donor's outcomes."""
import hashlib
import numpy as np

from scripts.repeat_citrate_condensation import donor_scores
from scripts.repeat_citrate_share import estimate


def replace_training(z, zero, donors, held):
    """Exchange matched training donors' share covariates, retaining the precursor basis."""
    groups = {k:np.flatnonzero(donors == k) for k in np.unique(donors[~held])}
    ordered = sorted(groups, key=lambda k: np.median(zero[groups[k]]))
    if len(ordered) < 2:
        raise ValueError('Replacement needs at least two training donors')
    end = len(ordered) if len(ordered)%2 == 0 else len(ordered)-3
    partners = [ordered[i^1] for i in range(end)]
    if end < len(ordered):
        partners.extend([ordered[-2], ordered[-1], ordered[-3]])
    result = z.copy()
    for k, other in zip(ordered, partners, strict=True):
        i, j = groups[k], groups[other]
        nearest = np.abs(zero[i, None]-zero[j]).argmin(1)
        result[i, 1:] = z[j[nearest], 1:]
    return result


def local(z, basis, y, donors, held, mode):
    """Choose one penalty by four-fold donor validation, then refit on the outer training set."""
    if (len(np.unique(donors[held])) != 1 or np.intersect1d(donors[held], donors[~held]).size
            or len(np.unique(donors[~held])) < 4):
        raise ValueError('Hold one entire donor out of a cohort of at least five')

    def fit(rows, test, penalty):
        inputs = z[rows]
        if mode == 'matched':
            inputs = replace_training(inputs, basis[rows, 0, 0], donors[rows], test)
        return estimate(inputs, basis[rows], y[rows], donors[rows], test, penalty,
                        mode='full' if mode=='matched' else mode)

    curve = {}
    selected = 0.
    if mode != 'constant':
        train = ~held
        people = donors[train]
        order = sorted(np.unique(people), key=lambda k: hashlib.sha256(f'share240/{k}'.encode()).digest())
        folds = [np.isin(people, order[i::4]) for i in range(4)]
        for penalty in (.01, .001, .0001, .00001):
            validation = np.full(y[train].shape, np.nan)
            for test in folds:
                validation[test], _ = fit(train, test, penalty)
            errors = .5 * np.abs(validation-y[train]).sum(1)
            if not np.isfinite(errors).all():
                raise ValueError('Incomplete inner validation')
            curve[penalty] = float(donor_scores(errors, people).mean())
        selected = min(curve, key=curve.get)
    prediction, share = fit(slice(None), held, selected)
    return prediction, share, selected, curve
