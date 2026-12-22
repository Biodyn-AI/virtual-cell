"""Learn per-person mixtures of direct forecasts using profiles of paired examples."""
import numpy as np
from scipy.special import softmax

from scripts.repeat_five_simplex import simplex

METHODS=('neighbors_uniform','neighbors_visible','neighbors_target','neighbors_correlation',
         'neighbors_rotated','neighbors_cohort','neighbors_marker','neighbors_joint')


def profile(x,y):
    if (x.shape!=(128,5) or y.shape!=(128,6) or any(
            not np.isfinite(t).all() or t.min()<0 for t in (x,y))):
        raise ValueError('Expected paired counts from 128 reference cells')
    logged=np.log1p(np.column_stack([x,y]).astype(float))
    mean,sd=logged.mean(0),logged.std(0)
    stats=np.column_stack([mean,sd,(logged==0).mean(0)])
    standard=(logged-mean)/np.maximum(.1,sd)
    correlations=standard[:,5:].T@standard[:,:5]/len(x)
    return np.column_stack([np.tile(stats[:5].ravel(),(6,1)),stats[5:],correlations])


def neighbors(train,test,labs):
    """The first axis indexes the main distance and six controls, in that order."""
    _,ids,sizes=np.unique(labs,return_inverse=True,return_counts=True)
    scale=np.maximum(.05,train.std(0))
    mean=train.mean(0)
    source=(train-mean)/scale
    target=(test-mean)/scale

    def distances(a,b):
        sq=(a[:,None]-b[None])**2
        return [v.mean(-1).transpose(0,2,1) for v in np.split(sq,[15,18],axis=3)]

    parts=distances(target,source)
    full=sum(parts)/3
    grouped=np.stack([source[ids==i].mean(0) for i in range(len(sizes))])
    pooled=sum(distances(target.mean(0,keepdims=True),grouped[ids]))/3
    costs=np.stack([full,np.zeros_like(full),*parts,np.roll(full,-1,axis=0),
                    np.broadcast_to(pooled,full.shape)])
    return softmax(-costs-np.log(sizes[ids]),axis=-1)


def weighted_cost(weights,training):
    """Sum in participant order, including for different memory layouts."""
    cost=np.zeros(training.shape[1:],dtype=float)
    for j,row in enumerate(training):
        cost+=weights[:,j,None,None]*row
    return cost


def fit(grams,profiles,labs,held):
    """Discard held losses before computing any scale, distance or coefficient."""
    mask=labs!=held
    if (not mask.any() or mask.all() or profiles.shape!=(len(labs),6,23) or
            grams.shape[:2]!=(len(labs),6) or grams.ndim!=4 or grams.shape[-1]!=grams.shape[-2]):
        raise ValueError('Expected multiple sites and complete per-marker inputs')
    training=grams[mask]
    if not np.isfinite(training).all() or not np.isfinite(profiles).all():
        raise ValueError('Invalid training measurements')
    source=labs[mask]
    for lab in np.unique(source):
        group=source==lab
        reference=training[group,:,0,0].mean(0)
        training[group]/=np.maximum(reference,1.e-6)[None,:,None,None]
    similarity=neighbors(profiles[mask],profiles[~mask],source)
    d=grams.shape[-1]
    coefficients=np.empty(((~mask).sum(),8,6,d))
    gap=0.
    ridge=.0001*np.eye(d)
    # Averages are linear in the training error products. Keep only the
    # per-person cost matrices in memory while fitting each group of six.
    for i in range(len(coefficients)):
        for method,k in enumerate([1,2,3,4,5,6,0,0]):
            local=weighted_cost(similarity[k,i],training)
            costs=local if method==6 else .5*(local+local.mean(0))
            for marker,cost in enumerate(costs):
                w,err=simplex(cost+ridge)
                coefficients[i,method,marker]=w
                gap=max(gap,err)
    effective=1./(similarity[0]**2).sum(-1)
    return coefficients,dict(gap=gap,min_effective=float(effective.min()),max_effective=float(effective.max()))


def decision(records):
    output={}
    for flag,keys in [('advance',['full']),('contribution',['neighbors_uniform','neighbors_rotated','neighbors_cohort'])]:
        checks=keys+(['full_65536'] if flag=='advance' else [])
        passed=[s for s,r in records.items() if all(
            k in r and r[k]['interval97_5'][0]>0 for k in checks)
            and (flag!='advance' or min(r['full']['leave_one_gain'])>0)]
        output[flag+'_sites']=passed
        output[flag]=len(passed)>=2 and all(r[k]['interval97_5'][1]>=0 for r in records.values() for k in keys)
    return output
