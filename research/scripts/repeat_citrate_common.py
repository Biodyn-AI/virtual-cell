"""Estimate isotope-share errors shared by six nested citrate forecasts."""
import numpy as np
from scripts import repeat_citrate_redistribution as base
from scripts.repeat_citrate_boundaries import checked_fit

ARMS = ('between','within','linked','rotated','common','weak','strong','joint')
NAMES = ['common/'+k for k in ARMS[:-1]]+['common579']


def effects(z, d, center, scale):
    """Split the consensus using only predicted shares from the same donor."""
    _, ids, counts = np.unique(d, return_inverse=True, return_counts=True)
    total = np.zeros((len(counts),6))
    np.add.at(total, ids, z)
    b = (total/counts[:,None])[ids]
    return (b-center)/scale, (z-b)/scale


def design(diff, between, within, arm):
    """Share the original response projection and intercept in all eight fits."""
    n = len(diff)
    inputs = np.column_stack([diff.reshape(n,36), np.full(n,.5)])
    prior = base.design(inputs,'diagonal')
    if arm == 'common':
        prior = prior[:,:,-6:]
    extra = {'between':[between], 'within':[within], 'linked':[between+within]}
    features = extra.get(arm, [between,within])
    return np.concatenate([prior]+[base.H[None]*f[:,None,:] for f in features], axis=2)


def projection_error(z, projected):
    """Solve the sum constraint by bisection independently of the sorted formula."""
    hi = z.max(1,keepdims=True)
    lo = hi-1.
    for _ in range(60):
        mid = (lo+hi)*.5
        excess = np.maximum(0.,z-mid).sum(1,keepdims=True)>1
        lo,hi = np.where(excess,mid,lo),np.where(excess,hi,mid)
    return float(abs(projected-np.maximum(0.,z-hi)).max())


def forecast(d, x, y, held):
    """Use only the six prior spectra for the receiving specimens."""
    if (x.shape!=(len(d),6,6) or y.shape!=(len(d),6) or not len(held)
            or held.shape!=(len(held),6,6) or np.unique(d).size<3
            or any(not np.isfinite(t).all() or t.min()<0 for t in (x,y,held))):
        raise ValueError('Require nested forecasts and complete training profiles')
    m, h = x[:,0].sum(1), held[:,0].sum(1)
    if (min(m.min(),h.min())<=0 or abs(y.sum(1)-m).max()>1.e-10
            or abs(x.sum(2)-m[:,None]).max()>1.e-10 or abs(held.sum(2)-h[:,None]).max()>1.e-10):
        raise ValueError('Mismatched labeled totals')
    original,info = base.forecast(x,m,d,y,held,h)
    prior = original[base.NAMES.index('redistribute/diagonal')]
    anchor = np.asarray(info['anchor'])
    shares, q = x/m[:,None,None], held/h[:,None,None]
    residual = y/m[:,None]-np.einsum('ijk,j->ik',shares,anchor)
    start = np.einsum('ijk,j->ik',q,anchor)
    _,ids,count = np.unique(d,return_inverse=True,return_counts=True)
    uniform = 1./(count[ids]*len(count))
    fit_weights = uniform*m/(uniform@m)
    z = shares.mean(1)
    center = uniform@z
    scale = max(1.e-6,np.sqrt(uniform@((z-center)**2).sum(1)))
    unit = info['s']

    def features(v, donors):
        mean = v.mean(1)
        return ((v-mean[:,None,:])/info['scale'], *effects(mean,donors,center,scale))

    diff,between,within = features(shares,d)
    query = features(q,np.zeros(len(q),dtype=int))
    # With both new inputs removed, recover the earlier estimator before
    # considering any of the new predictions for this held person.
    original_design = design(diff,between,within,'joint')[:,:,:42]
    coef,g0,err0,solver0 = checked_fit(original_design,residual/unit,fit_weights,.25,False)
    replayed = base.project(start+unit*(design(*query,'joint')[:,:,:42]@coef))*h[:,None]
    baseline_gap = float(abs(replayed-prior).max())
    if baseline_gap > 1.e-10:
        raise ArithmeticError('Could not reconstruct same-channel predictions')

    records,estimates = {},[]
    projection = 0.
    for arm in ARMS:
        b,w = between,within
        if arm == 'rotated':
            b,w = np.roll(b,1,axis=0),np.roll(w,1,axis=0)
        penalty = {'weak':.0625,'strong':1.}.get(arm,.25)
        coef,g,err,solver = checked_fit(design(diff,b,w,arm),residual/unit,fit_weights,
                                        penalty,False)
        change = design(*query,arm)@coef
        proposal = start+unit*change
        p = base.project(proposal)
        projection = max(projection,projection_error(proposal,p))
        if (abs(change.sum(1)).max()>1.e-11 or not np.isfinite(p).all()
                or p.min()<0 or projection>1.e-11 or abs(p.sum(1)-1.).max()>1.e-12):
            raise ArithmeticError('Unverified common adjustment or projection')
        records[arm] = dict(coefficients=coef.tolist(),gradient=g,replay=err,verified_by=solver)
        estimates.append(p*h[:,None])
    return np.stack(estimates),dict(anchor=anchor.tolist(),baseline=prior.tolist(),
         baseline_gap=baseline_gap,baseline_check=solver0,center=center.tolist(),
         scale=float(scale),unit=float(unit),methods=records,projection=projection,
         replay=max([err0]+[r['replay'] for r in records.values()]),
         gradient=max([g0]+[r['gradient'] for r in records.values()]))
