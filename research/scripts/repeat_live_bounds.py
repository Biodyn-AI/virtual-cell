"""Study 551. Hindsight limits for division probability updates. Never use as forecasts."""
from itertools import product,combinations
from math import factorial,prod
import numpy as np

CASES=('down','middle','free_total','lower_floor','both','original')


def assignment(b,y,free):
    """Minimum squared loss within a frame with binary observations and a norm cap."""
    n=len(b)
    if n==0:return b.copy()
    k=int(y.sum())
    if free:
        height=min(1.,np.linalg.norm(b)/np.sqrt(k)) if k else 0.
        return height*y
    if k==0 or k==n:return np.full(n,b.mean())
    # Symmetrizing within each class cannot increase squared error or squared norm.
    # The best event height is limited by the box, available sum and centered norm.
    upper=b.mean()+np.linalg.norm(b-b.mean())*np.sqrt((n-k)/(n*k))
    height=min(1.,b.sum()/k,upper)
    other=max(0.,(b.sum()-k*height)/(n-k))
    return np.where(y,height,other)


def frames(field,hour):
    order=np.lexsort((hour,field))
    split=(np.diff(hour[order])!=0)|(np.diff(field[order])!=0)
    return np.split(order,np.flatnonzero(split)+1)


def oracles(b,y,support,field,hour):
    """All decisions included. Never cross recording or issue time."""
    if (b.ndim!=1 or not len(b) or any(t.shape!=b.shape for t in (y,support,field,hour))
            or not 0<=b.min()<=b.max()<=1 or not np.isin(y,[0,1]).all() or support.dtype!=bool):
        raise ValueError('Require aligned probabilities, outcomes, support and image keys')
    table=np.repeat(b[:,None],len(CASES),axis=1)
    table[(b<.2)&(y==0),0]=0.
    original=support&(b>=.03)
    low=support&(b<.2)
    mid=low&original
    for ids in frames(field,hour):
        for j,mask in enumerate((mid,mid,low,low,original),1):
            use=ids[mask[ids]]
            if not len(use):continue
            base=b[use]
            free=CASES[j] in ('free_total','both')
            q=assignment(base,y[use],free)
            if (not 0<=q.min()<=q.max()<=1 or q@q>base@base+1.e-11
                    or (not free and abs(q.sum()-base.sum())>1.e-11)):
                raise ArithmeticError('Infeasible hindsight solution')
            table[use,j]=q
    return table


def early_bound(b,support,field,hour,loss,total):
    """Recording savings ceilings without using any individual event locations."""
    _,r,size=np.unique(field,return_inverse=True,return_counts=True)
    identity=size*loss-np.bincount(r,b*b)
    count=np.maximum(0,np.ceil(identity-1.e-10)).astype(int)
    if count.sum()!=total:raise ValueError('Split count lower bounds do not exhaust the panel total')
    assigned=(count-identity)*.5
    down=np.bincount(r,b*b*(b<.2))/size
    spread=np.zeros(len(size))
    mid=support&(b>=.03)&(b<.2)
    for ids in frames(field,hour):
        eligible=ids[mid[ids]]
        if len(eligible)>1:
            v=b[eligible]
            spread[r[ids[0]]]+=np.sum((v-v.mean())**2)
    # Event movements are at most twice the centered norm in Euclidean distance.
    # If all events combined get <3% they must all be fixed outside the middle set.
    eligible_count=np.where(assigned<.03-1.e-10,0,count)
    middle=(spread+4*np.sqrt(spread*eligible_count))/size
    return count,assigned,down,middle


def enumerate_six():
    """Each ordered draw is explicitly represented once."""
    return np.asarray(list(product(range(6),repeat=6)),dtype=np.int8)


def multiplicities(n):
    if n==275:
        draws=np.random.default_rng(548).multinomial(n,[1/n]*n,16384)
        return draws/n,np.ones(len(draws),int)
    if n not in (6,7):raise ValueError('Unknown recording panel')
    ways=np.array([np.diff((-1,)+cuts+(2*n-1,))-1 for cuts in combinations(range(2*n-1),n-1)])
    frequencies=np.asarray([factorial(n)//prod(factorial(int(v)) for v in x) for x in ways])
    if n==6:
        matrix=np.eye(6,dtype=int)[enumerate_six()].sum(1)
        distinct,counts=np.unique(matrix,axis=0,return_counts=True)
        np.testing.assert_array_equal(ways,distinct)
        np.testing.assert_array_equal(frequencies,counts)
    if frequencies.sum()!=n**n:raise ArithmeticError('Bad draw count')
    return ways/n,frequencies


def limits(values,weights,level):
    order=values.argsort()
    cdf=np.cumsum(weights[order])
    cut=cdf[-1]*np.array([(1-level)/2,(1+level)/2])
    return values[order[np.searchsorted(cdf,cut)]]
