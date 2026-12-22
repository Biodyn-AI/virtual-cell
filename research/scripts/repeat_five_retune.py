"""Adapt the 451 protein model using only 96/32 splits of paired reference cells."""
from copy import deepcopy
import hashlib

import torch
from torch.nn import functional as F
from scripts.repeat_five_categorical import correct
from scripts.repeat_five_cotrain import components
from scripts.repeat_five_rank import center
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_surface_network import GRID

DIRECT=('retune_short','retune_long','retune_shuffled','retune_personal',
        'retune_shared','retune_prior','retune_product','retune_all')


def split(paired,counts):
    if (paired.ndim!=3 or paired.shape[1] not in (96,128) or paired.shape[2]!=6
            or counts.ndim!=3 or counts.shape[0]!=len(paired) or counts.shape[2]!=6):
        raise ValueError('Require 96 or 128 measured examples with six outcomes')
    grid=torch.as_tensor(GRID[:-1],device=paired.device)
    middle=paired.kthvalue(paired.shape[1]//2,dim=1).values
    cut=grid[(middle[:,:,None]-grid).abs().argmin(2)]
    code=((counts>cut[:,None]).long()*(1 << torch.arange(6,device=paired.device))).sum(2)
    return cut,code


def forward(model,x,y):
    """Use 451's original computations with the reference count set by the support."""
    n=y.shape[1]
    if x.shape[1]<=n or x.shape[2]!=5 or len(x)!=len(y):
        raise ValueError('Expected visible inputs on paired examples and target rows')
    cut,labels = split(y,y)
    signs = model.basis[labels]
    summary = torch.cat([cut.to(x.dtype).log1p()/4,signs[:,:,model.order<=2].mean(1)],1)
    mid,tie = ranks(x)
    log = x.log1p()
    mean = log.mean(1,keepdim=True)
    sd = log.std(1,keepdim=True).clamp_min(.15)
    shifted = log-mean
    fraction = (x>0).to(x.dtype).mean(1,keepdim=True)
    h = model.start(torch.cat((log/4,shifted,shifted/sd,center(shifted,2),mid*2-1,tie,
                              mean.expand_as(x)/4,sd.expand_as(x),fraction.expand_as(x),
                              summary[:,None].expand(-1,x.size(1),-1)),2))
    h = h+model.blocks[0](h)
    h = h+model.pool(torch.cat([h.mean(1,keepdim=True),h.std(1,keepdim=True)],2))
    for layer in model.blocks[1:]:
        h = h+layer(h)
    h = model.norm(h)
    # With one pseudocount on both sides, the mean sign equals sum(signs)/(n+2).
    # Its inverse hyperbolic tangent is half the log odds in this sign convention.
    intercept = torch.atanh(signs.sum(1,keepdim=True)/(n+2.))*(model.order==1)
    mask = model.order<=2
    initial = (model.scale*model.head(h)+intercept)*mask
    a,b = (.25*model.maps(h).tanh()).chunk(2,dim=2)
    expected=(initial[:,:n]@model.basis.T).softmax(-1)@model.basis
    residual=(signs-expected)*mask
    residual[:,:,mask]+=components(y,cut)@model.effect
    change=correct(a[:,:n],b[:,:n],a[:,n:],b[:,n:],residual)
    return (initial[:,n:]+change*model.log_gain.exp())@model.basis.T


def step(model,x,y,shuffled):
    support=y[:,:96]
    predicted=forward(model,x,support)
    _,target=split(support,y[:,96:])
    return predicted,target.roll(1,1) if shuffled else target


def adapt(original,x,y,seed,shuffled,save):
    """Fit fresh cohort weights. The generator is independent of model initialization."""
    if (len(x)<8 or x.shape!=(len(y),128,5) or y.shape[1:]!=(128,6)
            or not save or min(save)<1 or len(set(save))!=len(save)):
        raise ValueError('Only paired examples from a single cohort are eligible')
    model=deepcopy(original).float().train()
    visible,hidden=x.float(),y.float()
    gen=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.00005)
    checkpoints={}
    trace=[]
    for i in range(1,max(save)+1):
        ids=torch.randperm(len(x),generator=gen)[:8,None]
        order=torch.rand(8,128,generator=gen).argsort(1)
        opt.zero_grad(set_to_none=True)
        logits,code=step(model,visible[ids,order],hidden[ids,order],shuffled)
        logp=logits.log_softmax(2)
        nll=-logp.gather(2,code[:,:,None]).mean()
        brier=(logp.exp()-F.one_hot(code,64)).square().sum(2).mean()
        loss=nll+2.*brier
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in save:
            checkpoints[i]=deepcopy(model.state_dict())
        stamp=hashlib.sha256(ids.numpy().tobytes()+order.numpy().tobytes()).hexdigest()
        trace.append((stamp,loss.item()))
    return checkpoints,trace
