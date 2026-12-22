"""Train an ordinal network to predict count distributions on the scored grid."""
from copy import deepcopy
import hashlib

import numpy as np
import torch

from scripts.repeat_surface_network import GRID

METHODS=('grid_source','grid_one','grid_first','grid_second','grid_mixture',
         'grid_balanced','grid_old','grid_direct')


def cdf(p,reference):
    """Integrate the cell's density up to each measured cumulative frequency."""
    if (p.ndim!=4 or p.shape[2:]!=(6,16) or reference.ndim!=3
            or reference.shape[0]!=len(p) or reference.shape[1] not in (96,128)
            or reference.shape[2]!=6 or not torch.isfinite(reference).all() or reference.min()<0):
        raise ValueError('Expected paired counts and 16 bins for each of six markers')
    grid=torch.as_tensor(GRID,device=p.device)
    width=torch.log1p(grid.to(p.dtype))
    frequency=(reference.unsqueeze(-1)<=grid[:-1]).sum(1).to(p.dtype)
    prior=(width[:-1]+width[1:])/(2.*width[-1])
    levels=(frequency+.25*prior)/(reference.size(1)+.25)
    bins=torch.arange(16,device=p.device)
    coverage=(16*levels.unsqueeze(-2)-bins[:,None]).clamp(0,1)
    return (p.transpose(1,2)@coverage).transpose(1,2)


def criterion(logits,reference,counts):
    if counts.shape!=logits.shape[:-1]:
        raise ValueError('Every prediction requires one training count')
    grid=torch.as_tensor(GRID,device=logits.device)
    truth=(counts.unsqueeze(-1)<=grid[:-1]).to(logits.dtype)
    widths=torch.log1p(grid.to(logits.dtype)).diff()
    predicted=cdf(logits.softmax(-1),reference)
    return ((predicted-truth).square()@widths).mean()


def overlap_check(p,reference,values):
    """Independently recover the grid probabilities by interval intersections."""
    widths=np.diff(np.log1p(GRID))
    left=np.arange(16)/16.
    peak=0.
    for marker in range(6):
        indices=np.searchsorted(GRID[:-1],reference[:,marker])
        count=np.bincount(indices,minlength=len(GRID))
        mass=count+.125*(np.r_[0.,widths]+np.r_[widths,0.])/widths.sum()
        edges=np.r_[0.,np.cumsum(mass)/mass.sum()]
        hi=np.minimum(left[:,None]+1/16.,edges[1:])
        lo=np.maximum(left[:,None],edges[:-1])
        transition=16*np.maximum(hi-lo,0.)
        direct=p[:,marker]@transition
        peak=max(peak,abs(direct.sum(1)-1.).max(),
                 abs(direct.cumsum(1)[:,:-1]-values[:,marker]).max())
    if (not np.isfinite(values).all() or peak>1.e-10 or values.min()<0.
            or values.max()>1.+1.e-12 or np.diff(values,axis=-1).min() < -1.e-12):
        raise ArithmeticError('Invalid count distribution or interval mismatch')
    return float(peak)


def adapt(original,x,y,seed,steps=128):
    """Reuse the participant and cell draws of study 501."""
    if len(x)<8 or x.shape!=(len(y),128,5) or y.shape[1:]!=(128,6) or steps<1:
        raise ValueError('Only paired examples from a single cohort are eligible')
    model=deepcopy(original).float().train()
    visible,hidden=x.float(),y.float()
    gen=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.00005)
    trace=[]
    for _ in range(steps):
        ids=torch.randperm(len(x),generator=gen)[:8,None]
        order=torch.rand(8,128,generator=gen).argsort(1)
        opt.zero_grad(set_to_none=True)
        measured=hidden[ids,order]
        logits=model(visible[ids,order],measured[:,:96])
        loss=criterion(logits,measured[:,:96],measured[:,96:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        stamp=hashlib.sha256(ids.numpy().tobytes()+order.numpy().tobytes()).hexdigest()
        trace.append((stamp,loss.item()))
    return model.state_dict(),trace
