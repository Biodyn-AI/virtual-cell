"""Learn two-hour division risk under simulated shifts in recorded split frequency."""
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from scripts.repeat_live_switch import simplex_fit,memberships

METHODS=tuple('odds_'+k for k in ('unchanged','outcome','rate','reversed','down','up',
                                     'weak','strong','common','removed','joint'))
SCENARIOS=(.5,1.,1.,2.)


def inputs(z,factor=1.):
    """Leave the cell models fixed and change the recent event odds only."""
    pilot,recent=logit(z[:,:2].clip(1.e-5,.99999)).T
    base=logit(z[:,[3,5]].mean(1).clip(1.e-5,.99999))
    offset=recent-pilot+np.log(factor)
    return np.column_stack([z[:,2:],expit(base+.5*offset),expit(base+offset)])


def augmented(z,groups,y,field,scenarios,mode='aligned'):
    """Treat each recording and scenario as one equally weighted training group."""
    _,record=np.unique(field,return_inverse=True)
    predictors=[];indices=[];blocks=[]
    for number,ratio in enumerate(scenarios):
        if ratio not in (.5,1.,2.):
            raise ValueError('Only half, unchanged or double odds are supported')
        factor={'outcome':1.,'reversed':1./ratio}.get(mode,ratio)
        repeats=np.ones(len(y),dtype=int)
        if ratio!=1. and mode!='rate':
            repeats[y==(ratio>1.)]+=1
        idx=np.repeat(np.arange(len(y)),repeats)
        indices.append(idx)
        predictors.append(inputs(z,factor)[idx])
        blocks.append(record[idx]*len(scenarios)+number)
    ids=np.concatenate(indices)
    return np.vstack(predictors),groups[ids],y[ids],np.concatenate(blocks)


def checked_fit(z,m,y,field,prior,penalty):
    """Fit on completed early rows, giving each recording equal total influence."""
    x=(m[:,:,None]*z[:,None,:]).reshape(len(m),-1)
    groups=np.kron(np.eye(m.shape[1]),np.ones((1,z.shape[1])))
    center=np.tile(prior,len(groups))
    _,i,count=np.unique(field,return_inverse=True,return_counts=True)
    wt=len(i)/(len(count)*count[i])
    ridge=penalty/len(groups)
    gram=x.T@(x*wt[:,None])+ridge*np.eye(len(center))
    rhs=x.T@(wt*y)+ridge*center
    w=simplex_fit(gram,rhs,groups)

    # Independently solve the constrained problem by sequential quadratic programming.
    # Constant scaling prevents loss of precision in the line search on large panels.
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
    return w.reshape(len(groups),-1),gap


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
    prior=y.sum()/(y.sum()+32.)
    center=np.array([0.,1.-prior,0.,0.,prior,0.])
    raw=inputs(z[n:])
    weights={}
    gaps=[]

    def fit(mode,scenarios=SCENARIOS,penalty=.125,design=groups):
        bank=augmented(z[:n],design[:n],y,field[:n],scenarios,mode)
        # checked_fit scales row weights to the expanded size. Scale the penalty equally.
        w,gap=checked_fit(*bank,center,penalty*len(bank[0])/n)
        weights['odds_'+mode]=w.tolist()
        pred=((design[n:]@w)*raw).sum(1)
        replay=sum(design[n:,k]*(raw@row) for k,row in enumerate(w))
        error=float(abs(pred-replay).max())
        if error>1.e-11:
            raise ArithmeticError('Mixture reconstruction failed')
        gaps.extend([gap,error])
        return pred

    predictions=[fit('unchanged',(1.,)),fit('outcome'),fit('rate'),fit('reversed'),
                 fit('down',(.5,1.)),fit('up',(1.,2.)),fit('weak',penalty=.03125),
                 fit('strong',penalty=.5),fit('common',design=np.ones((len(z),1)))]
    joint=fit('joint')
    removed=z[n:].copy()
    removed[:,1]=removed[:,0]
    predictions.extend([((groups[n:]@weights['odds_joint'])*inputs(removed)).sum(1),joint])
    return np.column_stack(predictions).clip(0,1),dict(weights=weights,maximum_gap=max(gaps))
