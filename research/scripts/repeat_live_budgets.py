"""Optimistic error limits using only historical per-frame risk budgets and counts."""
from typing import NamedTuple
import numpy as np


class Stats(NamedTuple):
    rec: np.ndarray
    hour: np.ndarray
    n: np.ndarray
    events: np.ndarray
    lost: np.ndarray
    total: np.ndarray
    energy: np.ndarray
    spread: np.ndarray

    def select(self,j):
        return Stats(*self[:5],*(v[:,[j]] for v in self[5:]))

    @property
    def saturation(self):
        positive = self.energy > 0.
        return float(np.max(np.divide(self.n[:,None],self.energy,where=positive,
                                       out=np.ones_like(self.energy)),initial=1.))


def aggregate(p,lag,f,h):
    """Collapse all methods together. Group centered sums use a second pass for flat forecasts."""
    if (p.ndim!=2 or not p.size or any(v.shape!=(len(p),) for v in (lag,f,h))
            or not 0.<=p.min()<=p.max()<=1. or not np.isfinite(f).all()
            or not np.isin(lag,np.arange(-1,9)).all()
            or not np.isin(h,np.arange(36,48,2)).all()):
        raise ValueError('Require historical probabilities and aligned eligible recordings')
    _,r = np.unique(f,return_inverse=True)
    order = np.lexsort((h,f))
    cuts = np.flatnonzero((np.diff(f[order])!=0)|(np.diff(h[order])!=0))
    groups = np.split(order,cuts+1)
    counts,methods = len(groups),p.shape[1]
    total = np.empty((counts,methods))
    energy,spread = np.empty_like(total),np.empty_like(total)
    first = np.array([group[0] for group in groups])
    n,events,lost = np.empty((3,counts),int)
    for i,ids in enumerate(groups):
        block = p[ids].astype(float,copy=False)
        n[i],events[i],lost[i] = len(ids),np.sum(lag[ids]>0),np.sum(lag[ids]<0)
        total[i] = block.sum(0)
        energy[i] = np.einsum('ij,ij->j',block,block)
        spread[i] = np.sum((block-total[i]/n[i])**2,axis=0)
    if np.any(np.bincount(r[lag>=0],minlength=int(r.max())+1)==0):
        raise ValueError('Some recording has no resolved rows')
    return Stats(r[first],h[first],n,events,lost,total,energy,spread)


def combine(s):
    """Pool budgets across time within each recording, preserving the total centered spread."""
    starts = np.r_[0,np.flatnonzero(np.diff(s.rec))+1]
    def sums(x):
        return np.add.reduceat(x,starts,axis=0)
    n,total = sums(s.n),sums(s.total)
    center = (total/n[:,None])[s.rec]
    between = s.n[:,None]*(s.total/s.n[:,None]-center)**2
    return Stats(s.rec[starts],np.zeros(len(starts),int),n,sums(s.events),sums(s.lost),
                 total,sums(s.energy),sums(s.spread+between))


def average(s,full,resolved):
    starts = np.r_[0,np.flatnonzero(np.diff(s.rec))+1]
    def score(value,size):
        return np.add.reduceat(value,starts,axis=0)/np.add.reduceat(size,starts)[:,None]
    return np.stack((score(full,s.n),score(resolved,s.n-s.lost)),axis=1)


def loss(s,fixed,scale=1.,envelope=False):
    """Return recording × endpoint × method minima. The resolved endpoint reuses full assignments."""
    if not scale>=1. or (envelope and fixed):
        raise ValueError('Require scale >= 1 and a free total for the envelope')
    n,k = s.n[:,None],s.events[:,None]
    q = np.max(s.energy,1,keepdims=True) if envelope else s.energy
    if fixed:
        mean = s.total/n
        mixed = (k>0)&(k<n)
        top = np.minimum(1.,s.total/np.maximum(k,1))
        if np.isfinite(scale):
            variance = s.spread+(scale-1.)*q
            top = np.minimum(top,mean+np.sqrt(variance*(n-k)/(n*np.maximum(1,k))))
        x = np.where(mixed,top,mean)
        z = np.where(mixed,(s.total-k*x)/np.maximum(1,n-k),mean).clip(0.,1.)
        if np.max(abs(k*x+(n-k)*z-s.total))>1.e-10:
            raise ArithmeticError('Fixed total changed')
    else:
        z = np.zeros_like(q)
        x = np.sqrt(scale*q/np.maximum(1,k)).clip(0.,1.) if np.isfinite(scale) else np.ones_like(q)
    if np.isfinite(scale) and np.any(k*x*x+(n-k)*z*z>scale*q+1.e-10):
        raise ArithmeticError('Exceeded a group budget')
    cost = k*(1.-x)**2+(n-k)*z*z
    return average(s,cost,cost-s.lost[:,None]*z*z)


def clocks(mask):
    return tuple(36+2*i for i in range(6) if mask & (1<<i))


def release(s,j):
    """Clock masks index scenarios. A relaxed clock can achieve zero error with hindsight."""
    floor = np.maximum(0.,np.sqrt(s.events)-np.sqrt(s.energy[:,j]))**2
    bits = 1<<((s.hour.astype(int)-36)//2)
    costs = floor[:,None]*((bits[:,None]&np.arange(64))==0)
    return average(s,costs,costs)


def minimal(passing):
    size = min((int(k).bit_count() for k in passing),default=7)
    return sorted(k for k in passing if int(k).bit_count()==size)
