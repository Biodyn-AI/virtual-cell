"""Cross-fitted convex combinations of transferred and locally fitted count laws."""
import numpy as np
from scipy.stats import rankdata

from scripts.repeat_five_shift import features
from scripts.repeat_surface_score import GRID, WIDTHS

WIDTH = WIDTHS / WIDTHS.sum()
METHODS = ('gating_tree', 'gating_neural', 'gating_local', 'gating_equal', 'gating_shared',
           'gating_marker', 'gating_rotated', 'gating_within', 'gating_between', 'gating_joint')


def local_inputs(x, query, y):
    """Use the same visible scaling as 537 and recompute summaries on 128 labels."""
    if y.shape != (128, 6) or not np.isfinite(y).all() or y.min() < 0:
        raise ValueError('Expected exactly 128 paired responses')
    pooled = np.vstack([x, query])
    ranks = (rankdata(pooled, axis=0) - .5) / len(pooled)
    basis = np.column_stack([np.vstack(features(x, query)), np.sqrt(12)*(ranks-.5)])
    log = np.log1p(y.astype(float))
    summary = np.r_[log.mean(0), log.std(0)]
    rows = np.column_stack([basis.clip(-3, 3), np.log1p(pooled.astype(float)),
                            np.broadcast_to(summary, (len(pooled),12))])
    return rows[:128], rows[128:]


def distances(p):
    """The last two axes index the four forecasts G, R, T, N and 64 thresholds."""
    g, r, t, n = np.moveaxis(p, -2, 0)
    return np.stack([(delta**2)@WIDTH for delta in (g-r, t-n, .5*(g+r-t-n))], axis=-1)


def coordinates(d, scale):
    a, b, c = np.moveaxis(d/scale, -1, 0)
    return np.stack([(a+.1)/(a+b+.2), c/(1+c)], axis=-1)


def memberships(z, rule):
    u, v = z[..., 0], z[..., 1]
    if rule == 'joint':
        return np.stack([(1-u)*(1-v), u*(1-v), (1-u)*v, u*v], axis=-1)
    if rule not in ('within', 'between'):
        raise ValueError('Unknown rule')
    a = u if rule == 'within' else v
    return np.stack([1-a, a], axis=-1)


def _project(z):
    """Euclidean projection of each row onto the unit simplex."""
    ordered = np.sort(z, axis=1)[:, ::-1]
    threshold = ((ordered.cumsum(1)-1)/np.arange(1,5)).max(1)
    return np.maximum(z-threshold[:, None], 0.)


def solve(p, y, basis, center, penalty):
    """Solve the small quadratic in cell-weighted deviations from the equal mixture.

    Accumulate the equations in batches. The projected step uses the exact
    spectral norm, and the directional gap tests every simplex independently.
    """
    groups = basis.shape[1]
    size = 4*groups
    gram, rhs = np.zeros((size,size)), np.zeros(size)
    variance = offset = 0.
    for start in range(0,len(p),512):
        sl = slice(start,start+512)
        mean = p[sl].mean(1)
        centered = p[sl]-mean[:,None]
        target = (y[sl,None] <= GRID[:-1])-mean
        design = (basis[sl,:,None,None]*centered[:,None]).reshape(-1,size,64)
        gram += ((design*WIDTH)@design.transpose(0,2,1)).sum(0)
        rhs += ((design*target[:,None])@WIDTH).sum(0)
        variance += ((centered**2)@WIDTH).sum()/4
        offset += ((target**2)@WIDTH).sum()
    variance = max(variance, len(p)*1.e-6)
    ridge = penalty*variance/groups
    prior = np.broadcast_to(center, (groups,4)).copy()
    h = (gram+ridge*np.eye(size))/variance
    b = (rhs+ridge*prior.ravel())/variance
    scale = np.linalg.eigvalsh(h)[-1]
    w = prior
    for _ in range(5000):
        grad = (h@w.ravel()-b).reshape(groups,4)
        gap = 2*np.sum(w*(grad-grad.min(1, keepdims=True)))
        if gap < 1.e-11:
            break
        w = _project(w-grad/scale)
    else:
        raise ArithmeticError('No certified minimum')
    # Evaluate the unpenalized objective again using the complete CDFs.
    predicted = np.einsum('ij,ijk->ik',basis@w,p,optimize=False)
    direct = (((predicted-(y[:,None] <= GRID[:-1]))**2)@WIDTH).mean()
    expanded = (offset + w.ravel()@gram@w.ravel() - 2*rhs@w.ravel())/len(p)
    if not abs(direct-expanded) < 1.e-11 or np.max(abs(w.sum(1)-1)) > 1.e-12:
        raise ArithmeticError('Direct and quadratic errors differ or weights are invalid')
    return w, float(gap)


def valid(p):
    return (np.isfinite(p).all() and p.min() >= -1.e-12 and p.max() <= 1.+1.e-12
            and np.diff(p,axis=-1).min() >= -1.e-12)


def fit(p, y):
    """Estimate the shared, marker and disagreement effects on held examples only."""
    n = len(y)
    if (not n or p.shape != (n,4,128,6,64) or y.shape != (n,128,6)
            or not np.isfinite(y).all() or y.min() < 0 or not valid(p)):
        raise ValueError('Need four aligned held curves per marker and cell')
    rows = p.transpose(0,2,3,1,4).reshape(-1,6,4,64)
    labels = y.reshape(-1,6)
    d = distances(rows)
    scale = d.mean(0).clip(min=1.e-6)
    uv = coordinates(d,scale)
    rolled = np.roll(uv.reshape(n,128,6,2),1,axis=1).reshape(uv.shape)
    shared, gap = solve(rows.reshape(-1,4,64), labels.ravel(), np.ones((labels.size,1)),
                        np.full(4,.25), .05)
    fitted = {'scale':scale, 'shared':shared}
    for key in ('marker','rotated','within','between','joint'):
        weights = []
        for j in range(6):
            if key == 'marker':
                a, prior, penalty = np.ones((len(rows),1)), shared[0], .25
            else:
                a = (memberships(rolled[:,j], 'joint') if key == 'rotated'
                     else memberships(uv[:,j],key))
                prior, penalty = fitted['marker'][j,0], .5
            w, err = solve(rows[:,j], labels[:,j], a, prior, penalty)
            gap = max(gap,err)
            weights.append(w)
        fitted[key] = np.stack(weights)
    return fitted, gap


def issue(p, fitted):
    """Return all ten forecasts for one participant, keeping cells in original order."""
    if p.ndim != 4 or p.shape[0] != 4 or p.shape[2:] != (6,64) or not valid(p):
        raise ValueError('Invalid grid or base prediction')
    x = p.transpose(1,2,0,3)
    uv = coordinates(distances(x),fitted['scale'])
    weights = [np.broadcast_to(fitted['shared'], (len(x),6,4)),
               np.broadcast_to(fitted['marker'][:,0], (len(x),6,4))]
    for key in ('rotated','within','between','joint'):
        a = (memberships(np.roll(uv,1,axis=0),'joint') if key == 'rotated'
             else memberships(uv,key))
        weights.append(np.einsum('nmg,mgk->nmk',a,fitted[key],optimize=False))
    w = np.stack(weights)
    if not np.max(abs(w.sum(-1)-1)) < 1.e-11 or w.min() < 0:
        raise ArithmeticError('Invalid convex mixture')
    blended = np.einsum('snmk,nmkt->snmt',w,x,optimize=False)
    values = np.concatenate([p[2:],p[2:].mean(0,keepdims=True),p.mean(0,keepdims=True),blended])
    if not valid(values):
        raise ArithmeticError('Invalid output distribution')
    return values.clip(0.,1.)
