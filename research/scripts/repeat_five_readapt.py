"""Adapt the 474 protein model using only 96/32 splits of paired reference cells."""
from copy import deepcopy
import hashlib

import torch
from torch.nn import functional as F
from scripts.repeat_five_retune import split
from scripts.repeat_five_cotrain import components
from scripts.repeat_five_rank import center
from scripts.repeat_percentile_learning import ranks

DIRECT=('readapt_short','readapt_long','readapt_shuffled','readapt_personal',
        'readapt_shared','readapt_prior','readapt_product','readapt_all')


def forward(model,x,y):
    """Use 474's original computations with the reference count set by the support."""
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
    # Recompute the expected signs and products at all three reference updates.
    observed=signs[:,:,mask]+components(y,cut)@model.effect
    prior=initial[:,:,mask]
    common,private,_=model.update(a[:,:n],b[:,:n],prior[:,:n],observed,3,True,True,False)
    return (prior[:,n:]+a[:,n:]@common+b[:,n:]@private)@model.basis[:,mask].T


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
