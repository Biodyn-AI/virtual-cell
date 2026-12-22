"""Fit monotone changes of confidence without changing the order of cells."""
import numpy as np

NAMES=['disp_total','disp_mean','disp_shift','disp_equal','disp_newest',
       'disp_light','disp_strong','disp_raw','disp_timing','disp_other','dispersion']
LIMIT=.95


def anchor(z,m,rate,name):
    if (name not in NAMES or z.ndim!=2 or z.shape[1]!=10 or np.any(np.asarray(m)<0)
            or not np.all((z>=0)&(z<=1)) or not np.all((np.asarray(rate)>=0)&(np.asarray(rate)<=1))):
        raise ValueError('Invalid pilot or anchor')
    if name=='disp_other':
        return (z[:,6]+z[:,8])/2
    h=(z[:,3]+z[:,7])/2
    if name=='disp_raw':
        return h
    if name=='disp_timing':
        h=z[:,7]
    return (m*h+16.*rate)/(m+16.)


def terms(p):
    return np.column_stack([p*(1.-p)**2,p**2*(1.-p)])


def assert_order(p,q):
    """Check all adjacent strict orders as well as equality classes."""
    i=np.argsort(p)
    if not np.all((q>=0.)&(q<=1.)) or not np.array_equal(np.sign(np.diff(p[i])),np.sign(np.diff(q[i]))):
        raise ValueError('Tie, ordering, or range changed')


def transform(p,w):
    if np.shape(w)!=(2,) or not np.all(np.abs(w)<=LIMIT):
        raise ValueError('Non-monotone coefficient range')
    # Evaluate from the near endpoint. Horner form avoids cancellation of
    # a large negative correction against an already small probability.
    a,b=w
    def from_zero(x,c,d):
        return x*(1.+c+x*(d-2.*c+(c-d)*x))
    return np.where(p<=.5,from_zero(p,a,b),1.-from_zero(1.-p,-b,-a))


def solve(gram,rhs,shift):
    # A strictly convex two-parameter problem has its minimum inside the box
    # or on an edge. On each edge the unconstrained optimum is one scalar.
    if shift:
        return np.full(2,np.clip(rhs.sum()/gram.sum(),-LIMIT,LIMIT))
    opt=np.linalg.solve(gram,rhs)
    if np.max(np.abs(opt))<=LIMIT:
        return opt
    edges=[]
    for i in [0,1]:
        j=1-i
        for sign in [-LIMIT,LIMIT]:
            v=np.zeros(2)
            v[i]=sign
            v[j]=np.clip((rhs[j]-gram[i,j]*sign)/gram[j,j],-LIMIT,LIMIT)
            edges.append(v)
    return min(edges,key=lambda v:v@gram@v-2.*v@rhs)


def fit(p,y,field,hour,name):
    """Pilot only. Each image is a recording and one forecast time."""
    if (name not in NAMES or not p.shape==y.shape==field.shape==hour.shape or not len(p)
            or not np.isin(y,[0.,1.]).all() or not np.all((p>=0.)&(p<=1.))):
        raise ValueError('Invalid pilot fit')
    if name=='disp_newest':
        keep=hour>hour.max()-12.
        p,y,field,hour=(v[keep] for v in (p,y,field,hour))
    _,f=np.unique(field,return_inverse=True)
    t=np.ones(len(p)) if name=='disp_equal' else np.exp2((hour-hour.max())/12.)
    weights=t/np.bincount(f,weights=t)[f]
    weights*=len(p)/weights.sum()
    z=np.column_stack([terms(p),y-p])
    if name!='disp_total':
        _,h=np.unique(hour,return_inverse=True)
        index=f*(h.max()+1)+h
        count=np.bincount(index)[index]
        for j in range(3):
            means=np.bincount(index,weights=z[:,j])[index]/count
            z[:,j]=means if name=='disp_mean' else z[:,j]-means
    penalty={'disp_light':.1,'disp_strong':10.}.get(name,1.)
    gram=z.T@(weights[:,None]*z)
    return solve(gram[:2,:2]+penalty*np.eye(2),gram[:2,2],name=='disp_shift')


def chronological(p,hour,coef):
    """Preserve distinct risks when two values round to the same binary64.

    Keep the already issued value. Move a newly issued collision at most
    one representable step, and stop if this cannot preserve the ordering.
    """
    prob=transform(p,coef)
    seen={}
    adjustments=0
    for i in np.argsort(hour,kind='stable'):
        risk=prob[i]
        previous=seen.setdefault(risk,p[i])
        if previous!=p[i]:
            prob[i]=np.nextafter(risk,0. if p[i]<previous else 1.)
            adjustments+=1
            if seen.setdefault(prob[i],p[i])!=p[i]:
                raise ValueError('More than one binary64 step needed')
    assert_order(p,prob)
    return prob,adjustments
