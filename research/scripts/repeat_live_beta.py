"""Cross-fit a monotone beta calibration on completed division forecasts."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from scripts.repeat_live_odds import SCENARIOS
from scripts.repeat_live_switch import simplex_fit
from scripts.repeat_live_specific import augmented,inputs,memberships

METHODS=tuple('beta_'+k for k in ('inside','unit','equal','no_rate','no_bias',
                                   'intercept','weak','strong','fixed','simple','joint'))


def _groups(z,birth):
    s=z[:,[3,5]].mean(1)
    return memberships(birth,s/(s+z[:,0].clip(1.e-5,.99999)))


def mixture(z,birth,field,y,query,known):
    """Repeat the single designated mixture from study 503 with the allowed early rows."""
    bank=augmented(z,_groups(z,birth),y,field,SCENARIOS)
    strength=y.sum()/(y.sum()+32.)
    center=np.zeros(14)
    center[[1,4]]=[1.-strength,strength]
    probs,groups,event,record=bank
    x=(groups[:,:,None]*probs[:,None,:]).reshape(len(probs),-1)
    _,index,count=np.unique(record,return_inverse=True,return_counts=True)
    wt=len(probs)/(len(count)*count[index])
    ridge=.125*len(probs)/len(y)/groups.shape[1]
    gram=x.T@(x*wt[:,None])+ridge*np.eye(x.shape[1])
    rhs=x.T@(wt*event)+ridge*np.tile(center,groups.shape[1])
    constraints=np.kron(np.eye(groups.shape[1]),np.ones((1,len(center))))
    w=simplex_fit(gram,rhs,constraints).reshape(-1,len(center))

    # From the original rows compute a bound on the entire remaining gain.
    # The tangent to this convex loss is minimized by taking the smallest
    # gradient component in each simplex. This also covers duplicate columns.
    errors=(probs*(groups@w)).sum(1)-event
    grad=(groups.T@(probs*(wt*errors)[:,None]))+ridge*(w-center)
    gap=float((grad*w).sum()-grad.min(1).sum())
    if not -1.e-9<=gap<=1.e-6:
        raise ArithmeticError('Uncertified mixture objective')
    return ((_groups(query,known)@w)*inputs(query)).sum(1).clip(0,1),gap


def crossfit(z,birth,field,y):
    units,indices=np.unique(field,return_inverse=True)
    if len(units)<2:
        raise ValueError('Require at least two recordings')
    folds=indices%min(6,len(units))
    p=np.empty(len(y))
    gaps=[]
    for group in np.unique(folds):
        withheld=folds==group
        train=~withheld
        p[withheld],gap=mixture(z[train],birth[train],field[train],y[train],
                                z[withheld],birth[withheld])
        gaps.append(gap)
    return p,folds,max(gaps)


def terms(z,p):
    pilot,recent=z[:,:2].clip(1.e-5,.99999).T
    s=p.clip(1.e-5,.99999)
    base=logit(pilot)
    return base,np.column_stack([np.ones(len(s)),np.log(s/pilot),
                                 np.log((1.-pilot)/(1.-s)),logit(recent)-base])


def calibrate(base,x,y,field,mode):
    """Fit the small constrained logistic model in its free coordinates."""
    n=len(y)
    _,i,count=np.unique(field,return_inverse=True,return_counts=True)
    wt=1./(len(count)*count[i])
    t=1. if mode in ('unit','intercept') else (y.sum()+16.)/(y.sum()+32.)
    center=np.array([0.,t,t,0.])
    if mode=='fixed':
        return center,0.
    penalty={'weak':4.,'strong':64.}.get(mode,16.)/n
    free={'equal':[0,1,3],'simple':[0,1],'no_rate':[0,1,2],
          'no_bias':[1,2,3],'intercept':[0]}.get(mode,[0,1,2,3])
    transform=np.eye(4)[:,free]
    if mode in ('equal','simple'):
        transform[2]=transform[1]
    # Coordinates are deviations. Penalize both slopes even if they are tied.
    lower=np.array([-t if j in (1,2) else -np.inf for j in free])
    bounds=[(v,None) for v in lower]
    def objective(delta):
        shift=transform@delta
        eta=base+x@(center+shift)
        value=wt@(np.logaddexp(0.,eta)-y*eta)+.5*penalty*(shift@shift)
        grad=transform.T@(x.T@(wt*(expit(eta)-y))+penalty*shift)
        return value,grad

    start=np.zeros(len(free))
    first=minimize(objective,start,jac=True,bounds=bounds,method='L-BFGS-B',
                   options={'ftol':1.e-15,'gtol':1.e-11,'maxiter':500,'maxls':60})
    second=minimize(objective,start,jac=True,bounds=bounds,method='SLSQP',
                    options={'ftol':1.e-14,'maxiter':500})
    # Compute the projected score again from the fitted probabilities.
    coef=center+transform@first.x
    residual=expit(base+x@coef)-y
    gradient=(x*wt[:,None]).T@residual+penalty*(coef-center)
    reduced=gradient[free].copy()
    if mode in ('equal','simple'):
        reduced[1]+=gradient[2]
    kkt=np.max(abs(first.x-np.maximum(lower,first.x-reduced)))
    gap=max(float(kkt),abs(float(first.fun-second.fun)))
    if (not first.success or not second.success or gap>1.e-6 or
            abs(first.fun-second.fun)>1.e-10 or min(coef[1:3])<0.):
        raise ArithmeticError((mode,first.message,second.message,kkt,first.fun-second.fun))
    return coef,gap


def forecasts(z,birth,hours,field,y):
    n=len(y)
    if (z.shape!=(len(hours),6) or any(v.shape!=hours.shape for v in (birth,field))
            or not (0<=z.min()<=z.max()<=1) or not np.isin(birth,[0,1]).all()
            or y.shape!=(n,) or not np.isin(y,[0,1]).all()
            or not np.array_equal(np.unique(hours[:n]),np.arange(24,36,2))
            or not np.array_equal(np.unique(hours[n:]),np.arange(36,48,2))):
        raise ValueError('Require aligned probabilities and completed early labels only')
    held,folds,held_gap=crossfit(z[:n],birth[:n],field[:n],y)
    raw,full_gap=mixture(z[:n],birth[:n],field[:n],y,z,birth)
    design=terms(z[:n],held)
    base,x=terms(z[n:],raw[n:])
    coefficients={}
    predictions=[]
    gaps=[held_gap,full_gap]
    for key in METHODS:
        mode=key[5:]
        train=terms(z[:n],raw[:n]) if mode=='inside' else design
        coef,gap=calibrate(*train,y,field[:n],mode)
        coefficients[key]=coef.tolist()
        predictions.append(expit(base+x@coef))
        gaps.append(gap)
    return np.column_stack(predictions),dict(coefficients=coefficients,maximum_gap=max(gaps),
                                              fold_sizes=np.bincount(folds).tolist(),nested=raw[n:])
