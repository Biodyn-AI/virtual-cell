"""Choose a combination of laboratory adaptation durations using measured examples."""
from itertools import combinations

import numpy as np
import torch

from scripts.repeat_five_retune import step

TIMES=(0,16,64,128,256,384)
DIRECT=('horizon_equal','horizon_best','horizon_shuffled','horizon_personal',
        'horizon_shared','horizon_prior','horizon_product','horizon_all')


def folds(n):
    if n-(n+3)//4<8:
        raise ValueError('Each training split must include eight people')
    order=np.random.default_rng(485).permutation(n)
    return [(np.setdiff1d(order,val),val) for val in np.array_split(order,4)]


def partitions(n):
    """For each of four partitions, rotate each block into the last 32 positions."""
    rng=torch.Generator().manual_seed(48501)
    order=torch.rand(4,n,128,generator=rng).argsort(-1)
    return torch.stack([p.roll(32*k,1) for p in order for k in range(4)])


@torch.no_grad()
def validate(networks,x,y,held):
    """Build the shared regression on 96 per person, score only the omitted people."""
    first,second=networks
    a,code=step(first,x,y,False)
    b,_=step(second,x,y,False)
    return ((a[held]+b[held])*.5).softmax(-1).numpy(),code[held].numpy()


def contrasts(probabilities,labels):
    def gram(code):
        residual=(probabilities-np.eye(64)[code]).reshape(6,-1)
        return (residual@residual.T)/code.size
    return gram(labels),gram(np.roll(labels,1,1))


def minimum(gram):
    """Enumerate all faces, then check the first-order conditions on the full simplex."""
    if (gram.shape!=(6,6) or not np.isfinite(gram).all()
            or np.max(abs(gram-gram.T))>1.e-11 or np.linalg.eigvalsh(gram)[0]<-1.e-10):
        raise ValueError('Expected a positive semidefinite error matrix')
    q=gram+.0001*np.eye(6)
    best=np.inf
    for size in range(1,7):
        for face in combinations(range(6),size):
            z=np.linalg.solve(q[np.ix_(face,face)],np.ones(size))
            if z.min()<0:
                continue
            w=np.zeros(6)
            w[list(face)]=z/z.sum()
            value=w@q@w
            if value<best:
                best,weights=value,w
    # Moving towards the best vertex bounds all possible first-order improvements.
    derivative=gram@weights+.0001*weights
    error=max(abs(weights.sum()-1.),abs(weights@derivative-derivative.min()))
    if error>1.e-10:
        raise ArithmeticError('Unverified duration mixture')
    return weights,error


def mix(probabilities,weights):
    if (probabilities.shape[0]!=6 or weights.shape!=(6,) or not np.isfinite(weights).all()
            or weights.min()<0 or abs(weights.sum()-1)>1.e-12):
        raise ValueError('Invalid checkpoint weights')
    return np.tensordot(weights,probabilities,axes=1)
