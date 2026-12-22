"""Calibrate two protein forecasts using the measured fraction below each threshold."""
from functools import cache
from itertools import combinations_with_replacement

import numpy as np

from scripts.repeat_five_gating import valid
from scripts.repeat_surface_score import GRID, WIDTHS


METHODS = ('bernstein_shared', 'bernstein_tied', 'bernstein_shrink', 'bernstein_weak',
           'bernstein_strong', 'bernstein_rotated', 'bernstein_swapped', 'bernstein_joint')
IDENTITY = np.repeat(np.arange(4)/3, 3)
WIDTH = WIDTHS/WIDTHS.sum()


def frequencies(y):
    """The three inner blocks use disjoint sets of 64 support and 32 query cells."""
    if y.shape != (len(y),96,6) or not np.isfinite(y).all() or y.min() < 0:
        raise ValueError('Require 96 retained paired cells per person')
    truth = y[...,None] <= GRID[:-1]
    counts = truth.reshape(len(y),3,32,6,64).sum(2)
    total = counts.sum(1,keepdims=True)
    return np.repeat((total-counts)/64,32,axis=1), total/96


def basis(p,u):
    a = np.stack(((1-p)**3, 3*p*(1-p)**2, 3*p**2*(1-p), p**3),axis=-1)
    b = np.stack(((1-u)**2, 2*u*(1-u), u**2),axis=-1)
    return (a[...,None]*b[...,None,:]).reshape(*p.shape,12)


@cache
def vertices(tied):
    """Binary monotone tables are determined by the first 1 in each row."""
    tables = []
    for cuts in combinations_with_replacement(range(4),4):
        t = np.arange(3)[None,:] >= np.array(cuts[::-1])[:,None]
        if t[0,0] or not t[-1,-1] or (tied and np.any(t[:,0]!=t[:,2])):
            continue
        tables.append(t.ravel())
    return np.array(tables,dtype=float)


def solve(q,b,tied):
    """Minimize c'Qc − 2b'c over the convex hull of feasible binary surfaces."""
    v = vertices(tied)
    active = [0]
    w = np.ones(1)
    for _ in range(160):
        c = w@v[active]
        gradient = 2*(q@c-b)
        best = int(np.argmin(v@gradient))
        gap = float((c-v[best])@gradient)
        if gap <= 1.e-9:
            return c,max(0.,gap)
        active.append(best)
        w = np.append(w,0.)
        # Fit on the affine span. If a weight would go negative, move only
        # as far as the first zero weight, remove that vertex and refit.
        while len(active)>1:
            rows = v[active]
            delta = rows[1:]-rows[0]
            z = np.linalg.solve(delta@q@delta.T,delta@(b-q@rows[0]))
            target = np.r_[1.-z.sum(),z]
            if target.min()>=0.:
                w = target
                break
            negative = np.flatnonzero(target<0.)
            ratio = w[negative]/(w[negative]-target[negative])
            k = ratio.argmin()
            w += ratio[k]*(target-w)
            w = np.delete(w,negative[k]).clip(min=0.)
            w /= w.sum()
            active.pop(negative[k])
    raise ArithmeticError('No certified monotone surface')


def equations(p,u,truth):
    """Keep the per-person quadratic terms for one marker."""
    z = basis(p,u).reshape(len(p),-1,12)
    weighted = z.transpose(0,2,1)*np.tile(WIDTH,p.shape[1])
    return weighted@z,(weighted@truth.reshape(len(p),-1,1))[...,0]


def fit(q,b,tied,scale):
    n = len(b)
    prior = .5*scale
    shared,gap = solve(q.sum(0)+prior*np.eye(12),b.sum(0)+prior*IDENTITY,tied)
    tables = [shared]
    gap /= 96*n
    strength = 4*scale
    for gram,linear in zip(q,b,strict=True):
        personal,err = solve(gram+strength*np.eye(12),linear+strength*shared,tied)
        tables.append(personal)
        gap = max(gap,err/96)
    return np.array(tables),gap


def calibrate(inner,query,y):
    n = len(y)
    if (n<2 or inner.shape!=(n,96,6,64) or query.shape!=(n,32,6,64)
            or not valid(inner) or not valid(query)):
        raise ValueError('Expected paired inner and outer cumulative probabilities')
    u,outer = frequencies(y)
    settings = {'base':1.,'weak':.25,'strong':4.,'tied':1.,'rotated':1.}
    tables = {name:np.empty((n+1,6,4,3)) for name in settings}
    tables['shrink'] = np.empty(6)
    forecasts = np.empty((n,8,32,6,64))
    largest = 0.
    for j in range(6):
        p,own = inner[:,:,j],u[:,:,j]
        truth = y[:,:,j,None] <= GRID[:-1]
        z = basis(query[:,:,j],outer[:,:,j])
        normal = equations(p,own,truth)
        for name,scale in settings.items():
            terms = normal if name!='rotated' else equations(p,np.roll(own,1,axis=0),truth)
            fitted,err = fit(*terms,name=='tied',scale)
            tables[name][:,j] = fitted.reshape(n+1,4,3)
            largest = max(largest,err)
            features = z if name!='rotated' else basis(query[:,:,j],np.roll(outer[:,:,j],1,axis=0))
            index = {'base':7,'weak':3,'strong':4,'tied':1,'rotated':5}[name]
            forecasts[:,index,:,j] = np.einsum('ncti,ni->nct',features,fitted[1:])
            if name=='base':
                forecasts[:,0,:,j] = z@fitted[0]
                forecasts[:,6,:,j] = np.einsum('ncti,ni->nct',z,np.roll(fitted[1:],1,axis=0))
        delta = own-p
        denominator = ((delta**2)@WIDTH).sum()
        alpha = np.clip((((truth-p)*delta)@WIDTH).sum()/denominator,0.,1.) if denominator else 0.
        tables['shrink'][j] = alpha
        forecasts[:,2,:,j] = query[:,:,j]+alpha*(outer[:,:,j]-query[:,:,j])
    if not valid(forecasts) or largest>=1.e-8:
        raise ArithmeticError('Invalid calibrated probabilities or optimum')
    # Only floating-point roundoff at 0 and 1 is clipped. No curve is reordered.
    return forecasts.clip(0.,1.),tables,largest
