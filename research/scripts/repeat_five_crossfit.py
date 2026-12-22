"""Calibrate conditional protein distributions on out-of-block reference predictions."""
import numpy as np
import torch

from scripts import repeat_five_cumulative as ordinal
from scripts import repeat_five_retrieval as retrieval
from scripts.repeat_five_grid import cdf, overlap_check
from scripts.repeat_five_component import project
from scripts.repeat_surface_score import GRID, WIDTHS

METHODS=('crossfit_base','crossfit_shared','crossfit_probability','crossfit_uncentered',
         'crossfit_rotated','crossfit_half','crossfit_adapted','crossfit_joint')


def hold(x,y,idx):
    """Expose the visible test profiles but only the other 96 outcomes per person."""
    n=len(x)
    if (x.shape!=(n,128,5) or y.shape!=(n,128,6) or idx.shape!=(n,32)
            or idx.dtype.kind not in 'ui' or idx.min()<0 or idx.max()>=128
            or np.diff(np.sort(idx,axis=1),axis=1).min()==0):
        raise ValueError('Require 32 distinct held cells within each participant')
    person=np.arange(n)[:,None]
    mask=np.ones((n,128),bool)
    mask[person,idx]=False
    visible=np.concatenate([x[mask].reshape(n,96,5),x[person,idx]],axis=1)
    return torch.as_tensor(visible,dtype=torch.float64),torch.as_tensor(y[mask].reshape(n,96,6),
                                                                      dtype=torch.float64)


@torch.no_grad()
def estimate(models,visible,paired,verify=False):
    """Compare direct simultaneous predictions with per-person checkpoint replay."""
    if len(models)!=4 or paired.shape!=(len(visible),96,6) or visible.shape[1:]!=(128,5):
        raise ValueError('Expected two models in each family and 96 paired rows')
    logits=[model(visible,paired) for model in models[:2]]
    rank=((logits[0]+logits[1])/2).softmax(-1)
    grid=cdf(rank,paired)
    matches=[model(visible,paired)[0] for model in models[2:]]
    gap=0.
    if verify:
        for i,net in enumerate(models):
            if i<2:
                rows,err=ordinal.estimate(net,visible,paired,check=True)
                gap=max(gap,err,float((torch.stack(rows)-logits[i]).abs().max()))
            else:
                rows,err=retrieval.estimate(net,visible,paired)
                direct=torch.stack([r['joint'] for r in rows])
                gap=max(gap,err,float((direct-matches[i-2]).abs().max()))
        for i in (0,-1):
            gap=max(gap,overlap_check(rank[i].numpy(),paired[i].numpy(),grid[i].numpy()))
    if not gap<1.e-9:
        raise ArithmeticError('Source probability replay failed')
    return grid.numpy().clip(0,1),(.5*(matches[0]+matches[1])).numpy().clip(0,1),gap


def design(g,r,x,center=True):
    """Build the 14 regressors at each count cutoff for one marker and participant."""
    p=(g+r)*.5
    scale=2*p-1
    z=np.empty((*p.shape,14))
    z[:,:,0]=1.
    z[:,:,1]=scale
    z[:,:,2]=4*(p-p.mean(0))
    z[:,:,3]=4*(g-r)
    z[:,:,4:9]=x[:,None]
    z[:,:,9:]=x[:,None]*scale[:,:,None]
    z*=(4*p*(1-p))[:,:,None]
    if center:
        z-=z.mean(0)
    return z


def solve(gram,rhs,check=False):
    """Eliminate the personal deviations, then verify both sets of normal equations."""
    n,d=rhs.shape
    common=gram.sum(0)+16*np.eye(d)
    system=gram+256*np.eye(d)
    inverse=np.linalg.inv(system)
    transfer=gram@inverse
    core=common-(transfer@gram).sum(0)
    adjusted=rhs.sum(0)-np.einsum('ijk,ik->j',transfer,rhs)
    b=np.linalg.solve(core,adjusted)
    diff=np.einsum('ijk,ik->ij',inverse,rhs-gram@b)
    residual=np.einsum('ijk,ik->ij',gram,b+diff)-rhs
    gap=max(abs(residual.sum(0)+16*b).max(),abs(residual+256*diff).max())
    if check:
        # Direct full system in terms of the common vector and all deviations.
        matrix=np.zeros(((n+1)*d,(n+1)*d))
        matrix[:d,:d]=common
        for i in range(n):
            sl=slice((i+1)*d,(i+2)*d)
            matrix[sl,:d]=matrix[:d,sl]=gram[i]
            matrix[sl,sl]=system[i]
        exact=np.linalg.solve(matrix,np.r_[rhs.sum(0),rhs.ravel()]).reshape(n+1,d)
        gap=max(gap,abs(exact[0]-b).max(),abs(exact[1:]-diff).max())
    if not gap<1.e-9:
        raise ArithmeticError('Residual regression failed independent equations')
    return b+diff,float(gap)


def fit(g,r,x,y,check=False):
    """Fit five coefficient banks on predictions for disjoint blocks of 32 cells."""
    n=len(x)
    if (x.shape!=(n,4,32,5) or y.shape!=(n,4,32,6)
            or g.shape!=y.shape+(64,) or r.shape!=g.shape):
        raise ValueError('Misaligned calibration rows')
    coefficients=np.zeros((n,5,6,14))
    gap=0.
    weights=np.tile(WIDTHS/WIDTHS.sum(),32)
    for k in range(6):
        gram=np.zeros((2,n,14,14))
        rhs=np.zeros((3,n,14))
        for i,block in np.ndindex(n,4):
            a,b=g[i,block,:,k],r[i,block,:,k]
            z=design(a,b,x[i,block],False)
            err=(y[i,block,:,k,None]<=GRID[:-1])-.5*(a+b)
            for raw in (1,0):
                if not raw:
                    z-=z.mean(0)
                    err-=err.mean(0)
                flat=z.reshape(-1,14)
                left=flat.T*weights
                gram[raw,i]+=left@flat
                rhs[raw,i]+=left@err.ravel()
            rhs[2,i]+=left@np.roll(err,1,axis=0).ravel()
        coefficients[:,1,k]=np.linalg.solve(gram[0].sum(0)+16*np.eye(14),rhs[0].sum(0))
        for col,raw,which,d in [(0,0,0,14),(2,0,0,4),(3,1,1,14),(4,0,2,14)]:
            coef,err=solve(gram[raw,:,:d,:d],rhs[which,:,:d],check)
            gap=max(gap,err)
            coefficients[:,col,k,:d]=coef
    return coefficients,gap


def issue(g,r,adapt_grid,adapt_match,x,coef):
    """Use the same fitted calibration on every query, before bounded projection."""
    if (g.shape!=(len(x),6,64) or x.shape!=(len(g),5) or coef.shape!=(5,6,14)
            or any(t.shape!=g.shape for t in (r,adapt_grid,adapt_match))):
        raise ValueError('Expected aligned query distributions and five coefficient sets')
    values=np.empty((8,*g.shape))
    gap=0.
    for k in range(6):
        a,b=g[:,k],r[:,k]
        base=.5*(a+b)
        raw=design(a,b,x,False)
        shared=raw-raw.mean(0)
        personal,common,partial,_,rotated=(shared@coef[:,k].T).transpose(2,0,1)
        full=raw@coef[3,k]
        u,v=adapt_grid[:,k],adapt_match[:,k]
        adapted=design(u,v,x)@coef[0,k]
        gap=max(gap,*(abs(z.mean(0)).max() for z in (personal,common,partial,rotated,adapted)))
        columns=np.stack([base,base+common,base+partial,base+full,base+rotated,base+.5*personal,
                          .5*(u+v)+adapted,base+personal])
        fitted,err=project(columns.reshape(-1,64))
        gap=max(gap,err)
        values[:,:,k]=fitted.reshape(columns.shape)
    if not gap<1.e-9:
        raise ArithmeticError('Unverified centering or projection')
    return values,float(gap)
