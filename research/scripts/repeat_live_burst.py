"""Estimate extra two-hour split risk from motion conditioned on the cell's history."""
import numpy as np
from scripts.repeat_live_synchrony import rotate

ARMS = ('history', 'dynamics', 'additive', 'age', 'speed', 'shape', 'rotated',
        'uncentered', 'weak', 'strong', 'direct', 'image', 'within', 'joint')
METHODS = tuple('burst_' + k for k in ARMS)


def features(x):
    """Distinguish a recent change in growth from a large or small current size."""
    age, known, complete, mother, visible, split, since = x[:, 1:8].T
    history = np.column_stack([
        known, age/(age+8.), known*(age-16.)/(age+16.),
        complete*np.clip((age+1.-mother)/8., -1., 1.), visible, split*np.exp(-since/2.)
    ])
    last = x[:, 17:19]
    previous = (x[:, 19:21]-last)/3.
    shape = np.tanh((previous-last)/(.05+x[:, 26:28]))
    recent, past, peak = x[:, [23,24,28]].T
    dynamics = np.column_stack([shape, (recent-past)/(.05+recent+past),
                                (recent-peak)/(.05+peak)])
    return history, dynamics


def fit(values, base, rate, field, y, ridge, residualize):
    """Remove predictable components of each column using training rows only."""
    n = len(y)
    _, group, counts = np.unique(field, return_inverse=True, return_counts=True)
    wt = counts.mean()/counts[group]
    scale = base*(1.-base)
    design = values*scale[:,None]
    offset = np.empty((0, values.shape[1]))
    stationarity = 0.
    if residualize:
        nuisance = np.column_stack([scale,scale*base/(.03+base),scale*rate/(.03+rate)])
        prior = nuisance[:n]
        gram = (prior.T*wt)@prior + 1.e-8*np.eye(3)
        offset = np.linalg.solve(gram,(prior.T*wt)@design[:n])
        design -= nuisance@offset
        stationarity = np.max(abs((prior.T*wt)@design[:n]-1.e-8*offset))
    train = design[:n]
    gram = (train.T*wt)@train + ridge*np.eye(train.shape[1])
    target = y-base[:n]
    coef = np.linalg.solve(gram,train.T@(wt*target))
    err = train.T@(wt*(target-train@coef))-ridge*coef
    gap = float(max(stationarity,np.max(abs(err))))
    if not np.isfinite(gap) or gap>1.e-7:
        raise ArithmeticError('Ridge normal equations failed')
    return design[n:]*coef, dict(coefficients=coef.tolist(), nuisance=offset.tolist(), stationarity=gap)


def forecasts(x, base, rate, guard, field, ix, y):
    """Receive early binary labels and an already issued guard_mean for the later block."""
    size, n = len(x), len(y)
    if (x.shape!=(size,30) or not 0<n<size or guard.shape!=(size-n,)
            or any(t.shape!=(size,) for t in (base,rate,field,ix))
            or len(np.unique(ix))!=size or not all(np.isfinite(v).all() for v in (x,field,ix))
            or any(not 0.<=p.min()<=p.max()<=1. for p in (base,rate,guard))
            or np.any(x[:,[1,4,7,23,24,26,27,28]]<0.)
            or not np.isin(x[:,[2,3,5,6]], [0,1]).all()
            or y.shape!=(n,) or not np.isin(y,[0,1]).all()
            or not np.array_equal(np.unique(x[:n,0]),np.arange(24,36,2))
            or not np.isin(x[n:,0],np.arange(36,48,2)).all()):
        raise ValueError('Require aligned training and issue rows with completed early labels only')
    history, dynamics = features(np.asarray(x,dtype=float))
    pred, checks = {}, {}
    for arm in ARMS:
        if arm in ('direct','image','within'):
            continue
        h = history[:,:3] if arm=='age' else history
        d = dynamics
        if arm=='rotated':
            d = dynamics[rotate(field,x[:,0],ix)]
        elif arm=='speed':
            d = dynamics[:,2:]
        elif arm=='shape':
            d = dynamics[:,:2]
        if arm=='history':
            values = h
        elif arm=='dynamics':
            values = d
        elif arm=='additive':
            values = np.column_stack([h,d])
        else:
            cross = (h[:,:,None]*d[:,None,:]).reshape(size,-1)
            values = np.column_stack([h,d,cross])
            del cross
        penalty = {'weak':.25,'strong':4.}.get(arm,1.)
        effects,checks[arm] = fit(values,base,rate,field[:n],y,penalty,arm!='uncentered')
        change = effects.sum(1)
        pred[arm] = guard + change
        del values
        if arm=='joint':
            # Apply the same learned increment before clipping in all transport controls.
            _,group,count = np.unique(np.column_stack([field[n:],x[n:,0]]),axis=0,
                                      return_inverse=True,return_counts=True)
            mean = (np.bincount(group,change)/count)[group]
            pred['direct'] = base[n:] + change
            pred['image'] = guard + mean
            pred['within'] = guard + change - mean
    return np.column_stack([pred[k] for k in ARMS]).clip(0.,1.), checks
