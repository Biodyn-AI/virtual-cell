"""Separate expected splits per image from differences in risk between its cells."""
import numpy as np
from scipy.optimize import brentq,minimize
from scripts import repeat_live_odds as odds
from scripts.repeat_live_specific import inputs,shifted
from scripts.repeat_live_switch import memberships,simplex_fit

METHODS=tuple('mass_'+k for k in ('fixed_total','fixed_cells','prior_total','recent',
                                  'uniform','prior_cells','clip','weak','strong','unchanged','joint'))


def frames(field,hour):
    return np.unique(np.column_stack([field,hour]),axis=0,return_inverse=True)[1]


def average(x,g):
    return np.bincount(g,x)/np.bincount(g)


def project(p,g,rate):
    """Project onto each bounded sum by a common shift, then clip to [0,1]."""
    count=np.bincount(g)
    target=count*rate
    lo=-np.ones(len(rate))
    hi=-lo
    for _ in range(50):
        mid=(lo+hi)/2
        total=np.bincount(g,np.clip(p+mid[g],0.,1.))
        lo=np.where(total<target,mid,lo)
        hi=np.where(total<target,hi,mid)
    q=np.clip(p+hi[g],0.,1.)
    # An independent scalar root calculation also covers single-cell images
    # and targets on the boundary where the shift need not be unique.
    order=np.argsort(g,kind='stable')
    check=np.empty_like(q)
    for ids,t in zip(np.split(order,np.cumsum(count)[:-1]),target,strict=True):
        values=p[ids]
        offset=brentq(lambda a:np.clip(values+a,0.,1.).sum()-t,-1.,1.,xtol=1.e-14)
        check[ids]=np.clip(values+offset,0.,1.)
    gap=max(np.max(abs(q-check)),np.max(abs(np.bincount(g,q)-target)))
    if gap>1.e-10:
        raise ArithmeticError('Image total or independent projection mismatch')
    return q,float(gap)


def moments(z,groups,hour,field,y,scenarios):
    """Split the joint Gram matrix of predictors and outcome by image.

    Multiplicities give exactly the same weights and means as duplicating
    observations, without materializing the full expanded training matrix.
    """
    _,record=np.unique(field,return_inverse=True)
    g=frames(field,hour)
    total=np.zeros((57,57))
    component=np.zeros_like(total)
    for factor in scenarios:
        copies=np.ones(len(y))
        if factor!=1.:
            copies[y==(factor>1.)]+=1
        size=np.bincount(record,copies)
        wt=copies*len(y)/(len(size)*len(scenarios)*size[record])
        values=np.column_stack([odds.inputs(z,factor),shifted(z,np.log(factor))])
        x=np.empty((len(y),57))
        x[:,:-1].reshape(len(y),4,14)[:]=groups[:,:,None]*values[:,None,:]
        x[:,-1]=y
        # The same row weight applies to every copy within each recording.
        sums=np.zeros((g.max()+1,57))
        np.add.at(sums,g,x*copies[:,None])
        means=sums/np.bincount(g,copies)[:,None]
        component+=means.T@(means*np.bincount(g,wt)[:,None])
        total+=x.T@(x*wt[:,None])
    return component,total-component


def solve(matrix,center,penalty):
    groups=np.kron(np.eye(4),np.ones((1,14)))
    gram=matrix[:-1,:-1]+penalty/4*np.eye(56)
    rhs=matrix[:-1,-1]+penalty/4*center
    w=simplex_fit(gram,rhs,groups)
    scale=max(1.,np.max(np.diag(gram))/10.)

    def objective(v):
        gradient=gram@v-rhs
        return float(v@(gradient-rhs))*.5/scale,gradient/scale

    check=minimize(objective,center,jac=True,method='SLSQP',bounds=[(0.,1.)]*len(w),
                   constraints={'type':'eq','fun':lambda v: groups@v-1.,'jac':lambda v: groups},
                   options={'ftol':1.e-14,'maxiter':500})
    gap=abs(objective(w)[0]-check.fun)*scale
    if not check.success or gap>1.e-6 or np.max(abs(groups@check.x-1.))>1.e-8:
        raise ArithmeticError((check.message,gap))
    return w.reshape(4,14),float(gap)


def forecasts(z,birth,hours,field,y):
    n=len(y)
    if (z.shape!=(len(hours),6) or any(v.shape!=hours.shape for v in (birth,field))
            or not (0<=z.min()<=z.max()<=1) or not np.isin(birth,[0,1]).all()
            or y.shape!=(n,) or not np.isin(y,[0,1]).all()
            or not np.array_equal(np.unique(hours[:n]),np.arange(24,36,2))
            or not np.array_equal(np.unique(hours[n:]),np.arange(36,48,2))):
        raise ValueError('Require aligned probabilities and completed early labels only')
    s=z[:,[3,5]].mean(1)
    groups=memberships(birth,s/(s+z[:,0].clip(1.e-5,.99999)))
    prior=np.zeros(14)
    prior[4]=y.sum()/(y.sum()+32.)
    prior[1]=1.-prior[4]
    center=np.tile(prior,4)
    training=z[:n],groups[:n],hours[:n],field[:n],y
    image,cell=moments(*training,odds.SCENARIOS)
    g=frames(field[n:],hours[n:])
    query=inputs(z[n:])
    weights={}
    solver_gaps=[]
    projection_gaps=[]

    def apply(key,gram,penalty=.125):
        w,gap=solve(gram,center,penalty)
        weights[key]=w.tolist()
        solver_gaps.append(gap)
        return ((groups[n:]@w)*query).sum(1).clip(0,1)

    def combine(a,c):
        p,gap=project(c,g,average(a,g))
        projection_gaps.append(gap)
        return p

    nested=apply('shared',image+cell)
    total=apply('image',image)
    delta=apply('within',cell)
    held=query@prior
    recent=z[n:,1]
    if np.max(abs(recent-average(recent,g)[g]))>1.e-10:
        raise ValueError('Recent rates differ within an image')
    mean=average(total,g)[g]
    unclipped=delta-average(delta,g)[g]+mean
    predictions=[combine(nested,delta),combine(total,nested),combine(held,delta),
                 combine(recent,delta),mean,combine(total,held),unclipped.clip(0.,1.)]
    for name,lam in [('weak',.03125),('strong',.5)]:
        predictions.append(combine(apply(name+'_image',image,lam),apply(name+'_within',cell,lam)))
    a,c=moments(*training,(1.,))
    predictions.append(combine(apply('original_image',a),apply('original_within',c)))
    joint=combine(total,delta)
    predictions.append(joint)
    return np.column_stack(predictions),dict(weights=weights,maximum_gap=max(solver_gaps),
             projection=max(projection_gaps),nested=nested,frames=int(g.max()+1),
             clipped=int(np.sum((unclipped<0)|(unclipped>1))))
