"""Adapt the source weights for two-hour division risk to observed birth and warning strength."""
import numpy as np
from scipy.optimize import minimize

METHODS=tuple('switch_'+k for k in ('constant','birth','warning','rotated','wrong_birth',
                                     'no_rates','uniform','weak','strong','fixed','joint'))


def memberships(h,u):
    """Interpolate between low and high warning inside each observed history group."""
    if h.shape!=u.shape or not np.isin(h,[0,1]).all() or not (0<=u.min()<=u.max()<=1):
        raise ValueError('Require a birth indicator and a warning fraction per row')
    return np.column_stack([(1-h)*(1-u),(1-h)*u,h*(1-u),h*u])


def simplex_fit(gram,rhs,groups):
    """Active-set solve on a product of simplexes, with an explicit reduced-cost check."""
    weights=groups.T@(1./groups.sum(1))
    free=np.ones_like(rhs,dtype=bool)
    for _ in range(10*len(rhs)):
        a=groups[:,free]
        system=np.block([[gram[free][:,free],a.T],[a,np.zeros((len(a),len(a)))]])
        solution=np.linalg.solve(system,np.r_[rhs[free],np.ones(len(a))])
        proposal=np.zeros_like(rhs)
        proposal[free]=solution[:-len(a)]
        if proposal.min() < -1.e-12:
            # Follow the direction only up to the first newly active constraint.
            rows=np.flatnonzero(proposal<0.)
            steps=weights[rows]/(weights[rows]-proposal[rows])
            k=steps.argmin()
            weights+=steps[k]*(proposal-weights)
            weights[rows[k]]=0.
            free[rows[k]]=False
            continue
        weights=np.maximum(proposal,0.)
        costs=gram@weights-rhs+groups.T@solution[-len(a):]
        if costs.min()>=-1.e-10:
            if max(np.max(abs(costs[free])),np.max(abs(groups@weights-1)))>1.e-9:
                raise ArithmeticError('Uncertified mixture optimum')
            return weights
        free[costs.argmin()]=True
    raise ArithmeticError('No certified optimum')


def learn(z,m,y,field,prior,penalty):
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
    def objective(v):
        gradient=gram@v-rhs
        return float(v@(gradient-rhs))*.5,gradient

    check=minimize(objective,center,jac=True,method='SLSQP',bounds=[(0.,1.)]*len(w),
                   constraints={'type':'eq','fun':lambda v: groups@v-1.,'jac':lambda v: groups},
                   options={'ftol':1.e-12,'maxiter':500})
    gap=abs(objective(w)[0]-check.fun)
    if not check.success or gap>1.e-6 or np.max(abs(groups@check.x-1.))>1.e-8:
        raise ArithmeticError((check.message,gap))
    return w.reshape(len(groups),-1),gap


def forecasts(z,field,hours,birth,y):
    """All membership and rotation operations are local to a single image."""
    n=len(y)
    if (z.shape!=(len(hours),6) or field.shape!=hours.shape or birth.shape!=hours.shape
            or not (0<=z.min()<=z.max()<=1) or y.shape!=(n,) or not np.isin(y,[0,1]).all()
            or not np.array_equal(np.unique(hours[:n]),np.arange(24,36,2))
            or not np.array_equal(np.unique(hours[n:]),np.arange(36,48,2))):
        raise ValueError('Expected six aligned forecasts, two clock blocks and early labels only')
    s=z[:,[3,5]].mean(1)
    u=s/(s+z[:,0].clip(1.e-5,.99999))
    m=memberships(birth,u)
    order=np.lexsort((hours,field))
    boundary=(np.diff(hours[order])!=0)|(np.diff(field[order])!=0)
    wrong=np.arange(len(order))
    for block in np.split(order,np.flatnonzero(boundary)+1):
        wrong[block]=np.roll(block,1)
    a=y.sum()/(y.sum()+32.)
    center=np.array([0.,0.,0.,1.-a,0.,a])
    weights={}
    gaps=[]

    def fit(mode,design,prior=center,penalty=.125,first=0):
        inputs=z[:,first:]
        w,gap=learn(inputs[:n],design[:n],y,field[:n],prior[first:],penalty)
        weights['switch_'+mode]=w.tolist()
        gaps.append(gap)
        return np.sum(inputs[n:]*(design[n:]@w),axis=1)

    estimates=[fit('constant',np.ones((len(z),1))),
               fit('birth',np.column_stack([1-birth,birth])),
               fit('warning',np.column_stack([1-u,u])),
               fit('rotated',m[wrong]),fit('wrong_birth',memberships(birth[wrong],u)),
               fit('no_rates',m,first=2),fit('uniform',m,prior=np.full(6,1./6)),
               fit('weak',m,penalty=.03125),fit('strong',m,penalty=.5)]
    joint=fit('joint',m)
    fixed=m[:n].mean(0)@np.asarray(weights['switch_joint'])
    weights['switch_fixed']=[fixed.tolist()]
    estimates.extend([z[n:]@fixed,joint])
    return np.column_stack(estimates).clip(0,1),dict(weights=weights,maximum_gap=max(gaps))
