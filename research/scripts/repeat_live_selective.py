"""Calibrate motion only among supported cells already at risk of division."""
import numpy as np
from scipy.special import logit
from scripts.repeat_live_affine import anchor,fit,spatial

METHODS=tuple('selective_'+tag for tag in (
    'raw','sum','whole','ordinary','ordinary_whole','ordinary_raw','frozen','frozen_raw',
    'slope','motion','rotated','weak','strong','joint'))


def fixed_sum(raw,total):
    """Add a common shift. Inputs span at most one, so only one bound can bind."""
    free=np.ones(len(raw),bool)
    q=np.zeros_like(raw)
    while free.any():
        q[free]=raw[free]+(total-q[~free].sum()-raw[free].sum())/free.sum()
        outside=(q<0.)|(q>1.)
        if not outside.any():break
        q[outside]=np.clip(q[outside],0.,1.)
        free[outside]=False
    return q


def project(raw,b,cap=True):
    """Euclidean projection with the anchor sum, unit box and optional squared norm cap."""
    raw,b=np.asarray(raw,float),np.asarray(b,float)
    if (b.ndim!=1 or raw.shape!=b.shape or not len(b)
        or not 0.<=b.min()<=b.max()<=1. or not 0.<=raw.min()<=raw.max()<=1.):
        raise ValueError('Require aligned finite probabilities')
    if len(b)==1 or (cap and b.max()==b.min()):return b.copy()
    total=b.sum()
    q=fixed_sum(raw,total)
    limit=b@b
    if not cap or q@q<=limit:return q

    # KKT gives q = clip(t * raw + shift, 0, 1) with t in [0,1].
    # Try the interior solution, then bisect on t when a box bound is active.
    delta=raw-raw.mean()
    q=b.mean()+delta*(np.linalg.norm(b-b.mean())/max(np.linalg.norm(delta),1.e-30))
    if q.min()>=0 and q.max()<=1:return q
    lo,hi=0.,1.
    for _ in range(50):
        t=(lo+hi)*.5
        q=fixed_sum(raw*t,total)
        if q@q<=limit:lo=t
        else:hi=t
    return fixed_sum(raw*lo,total)


def groups(mask,f,h):
    ids=np.flatnonzero(mask)
    if not len(ids):return
    ids=ids[np.lexsort((h[ids],f[ids]))]
    cut=(np.diff(f[ids])!=0)|(np.diff(h[ids])!=0)
    yield from np.split(ids,np.flatnonzero(cut)+1)


def redistribute(raw,b,mask,f,h,cap=True):
    q=b.copy()
    for ids in groups(mask,f,h):
        q[ids]=project(raw[ids],b[ids],cap)
    return q


def support_counts(mask,support,f,h,y=None):
    sizes=np.array([len(ids) for ids in groups(mask,f,h)],int)
    counts=dict(rows=len(f),supported=int(support.sum()),selected=int(mask.sum()),
                frames=len(list(groups(np.ones(len(f),bool),f,h))),
                singles=int((sizes==1).sum()),multiple=int((sizes>=2).sum()),
                multiple_rows=int(sizes[sizes>=2].sum()),
                multiple_recordings=len({f[ids[0]] for ids in groups(mask,f,h) if len(ids)>1}))
    if y is not None:counts['selected_splits']=int(y[mask].sum())
    return counts


def forecasts(positions,z,field,hour,ix,y):
    """Supply only early outcomes. z contains pilot, recent, ranked and timing."""
    n=len(y)
    if (not 0<n<len(ix) or hour.shape!=ix.shape or z.shape!=(len(ix),4)
        or not 0<=z.min()<=z.max()<=1 or not np.isin(y,[0,1]).all() or y.ndim!=1
        or not np.array_equal(np.unique(hour[:n]),np.arange(24,36,2))
        or not np.array_equal(np.unique(hour[n:]),np.arange(36,48,2))):
        raise ValueError('Need 24–34 h training and 36–46 h application rows')
    support,columns=spatial(positions,field,hour,ix)
    prior=anchor(z,int(y.sum()))
    selected=support&(prior>=.03)
    b,f,h,mask=prior[n:],field[n:],hour[n:],selected[n:]
    motion=columns['joint']
    slope=logit(prior.clip(1.e-5,.99999))[:,None]
    design=np.column_stack([motion,slope])
    rotated=design.copy()
    for ids in groups(selected,field,hour):
        order=ids[np.argsort(ix[ids])]
        rotated[order,:5]=motion[np.roll(order,1)]
    stats=dict(early=support_counts(selected[:n],support[:n],field[:n],hour[:n],y),
               query=support_counts(mask,support[n:],f,h),fits={})

    def calibrate(tag,x,train=selected,penalty=64.):
        # The same fit may be tested in both the restricted and ordinary query sets.
        used=np.r_[train[:n],support[n:]]
        q,info=fit(x,prior,y,field[:n],used,penalty)
        stats['fits'][tag]=info
        return q

    def limit(q,eligible=mask,cap=True):
        return redistribute(q,b,eligible,f,h,cap)

    raw=calibrate('joint',design)
    ordinary=calibrate('ordinary',design,support)
    frozen=calibrate('frozen',motion,support)
    q=dict(raw=np.where(mask,raw,b),sum=limit(raw,cap=False),whole=limit(raw,support[n:]),
           ordinary=limit(ordinary),ordinary_whole=limit(ordinary,support[n:]),ordinary_raw=ordinary,
           frozen=limit(frozen),frozen_raw=np.where(mask,frozen,b),
           slope=limit(calibrate('slope',slope)),motion=limit(calibrate('motion',motion)),
           rotated=limit(calibrate('rotated',rotated)),
           weak=limit(calibrate('weak',design,penalty=16.)),
           strong=limit(calibrate('strong',design,penalty=256.)),joint=limit(raw))
    return np.column_stack([q[tag.removeprefix('selective_')] for tag in METHODS]),stats,mask
