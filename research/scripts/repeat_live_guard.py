"""Pool conflicting division warnings separately within each recording and image."""
import numpy as np
from scipy.special import expit, logit

METHODS = tuple('guard_'+name for name in (
    'alarm', 'priority', 'mean', 'sort', 'alarm_order', 'rotated', 'flat', 'alarm_only',
    'sparse', 'dense', 'equal', 'fast', 'slow', 'joint'))


def local_adjustment(base, recent, pilot):
    """Use only the current recording's observed rate change."""
    def odds(p):
        return logit(np.clip(p, 1.e-5, .99999))
    return expit(odds(base) + odds(recent) - odds(pilot))


def project(values, priority):
    """Least squares projection, keeping all equal-priority cells together."""
    if (values.ndim != 1 or priority.shape != values.shape or not len(values)
            or not np.isfinite(priority).all() or not 0. <= values.min() <= values.max() <= 1.):
        raise ValueError('Require nonempty aligned probability and priority vectors')
    order = np.argsort(priority, kind='stable')
    starts = np.r_[0, 1+np.flatnonzero(np.diff(priority[order]) != 0)]
    lengths = np.diff(np.r_[starts, len(order)])
    sums = np.add.reduceat(values[order].astype(float), starts)
    # First pool the exact tie groups. Merge neighbors while their means decrease.
    stack = []
    for total, size in zip(sums.tolist(), lengths.tolist()):
        while stack and stack[-1][0]*size > total*stack[-1][1]:
            left, count = stack.pop()
            total += left
            size += count
        stack.append((total, size))
    out = np.empty(len(order))
    out[order] = np.repeat([total/size for total, size in stack], [size for _, size in stack])
    return out


def forecasts(z, field, hour, ix, events):
    """Columns are switch, radius, context base, recent, pilot and deformation."""
    n = len(z)
    if (not n or z.shape != (n, 6) or not 0. <= z.min() <= z.max() <= 1.
            or any(t.shape != (n,) for t in (field, hour, ix))
            or len(np.unique(ix)) != n or not np.isin(hour, np.arange(36, 48, 2)).all()
            or not isinstance(events, (int, np.integer)) or events < 0):
        raise ValueError('Expected aligned historical forecasts and an early event count')
    switch, radius, base, recent, pilot, deformation = z.astype(float).T
    locally_adjusted = local_adjustment(base, recent, pilot)
    t = events/(events+32.)
    alarm = (1.-t)*switch + t*locally_adjusted
    priority = (1.-t)*radius + t*deformation
    mean = .5*(alarm+priority)
    roster = np.lexsort((ix, hour, field))
    cuts = (np.diff(field[roster]) != 0) | (np.diff(hour[roster]) != 0)
    out = np.empty((n, len(METHODS)))
    for ids in np.split(roster, 1+np.flatnonzero(cuts)):
        a, r, m = alarm[ids], priority[ids], mean[ids]
        ordered = np.empty(len(ids))
        ordered[np.lexsort((ix[ids], m, r))] = np.sort(m)
        controls = []
        for weight in (0., 1., .5, events/(events+8.), events/(events+128.)):
            first = (1.-weight)*switch[ids] + weight*locally_adjusted[ids]
            second = (1.-weight)*radius[ids] + weight*deformation[ids]
            controls.append(project(.5*(first+second), second))
        out[ids] = np.column_stack([
            a, r, m, ordered, project(m, a), project(m, np.roll(r, 1)),
            np.full(len(m), m.mean()), project(a, r), *controls, project(m, r)])
    return out
