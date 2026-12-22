"""Update an ordinal predictor on 96/32 splits of a laboratory's paired cells."""
from copy import deepcopy
import hashlib

import torch

from scripts.repeat_five_categorical import correct
from scripts.repeat_five_ordinal import bins,balance,midpoints
from scripts.repeat_five_rank import center
from scripts.repeat_percentile_learning import ranks

DIRECT=('rerank_short','rerank_long','rerank_shuffled','rerank_direct')
METHODS=DIRECT+('rerank_fit_short','rerank_fit_long','rerank_fit_shuffled','rerank')


def forward(model,x,y):
    """Apply the frozen ordinal architecture at 96 or 128 support rows."""
    n=y.shape[1]
    if (n not in (96,128) or x.ndim!=3 or y.shape!=(len(x),n,6)
            or x.shape[1]<=n or x.shape[2]!=5):
        raise ValueError('Expected visible data and 96 or 128 paired cells')
    stride=n//16
    summary=y.sort(1).values[:,stride-1::stride].flatten(1).log1p()/4.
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
    a,b=(.25*model.maps(h).tanh()).chunk(2,dim=2)
    initial=.3*model.head(h).reshape(len(x),x.shape[1],6,16)
    residual=bins(y)[0]-initial[:,:n].softmax(-1)
    prior=initial[:,n:]
    shift=correct(a[:,:n],b[:,:n],a[:,n:],b[:,n:],residual.flatten(2))
    return prior+model.log_gain.exp()*shift.reshape_as(prior)


def objective(logits,counts):
    labels,mid=bins(counts)
    # A midrank compares each cell to n-1 other cells but divides by n.
    n=counts.shape[1]
    adjusted=.5+(mid-.5)*(767*n/(768*(n-1)))
    p=balance(logits,6)
    mse=(midpoints(p)-adjusted).square().mean()
    entropy=-(labels*p.clamp_min(1.e-30).log()).sum(-1).mean()
    return 16*mse+.25*entropy


def step(model,x,y,shuffled):
    predicted=forward(model,x,y[:,:96])
    target=y[:,96:]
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
        logits,held=step(model,visible[ids,order],hidden[ids,order],shuffled)
        loss=objective(logits,held)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in save:
            checkpoints[i]=deepcopy(model.state_dict())
        stamp=hashlib.sha256(ids.numpy().tobytes()+order.numpy().tobytes()).hexdigest()
        trace.append((stamp,loss.item()))
    return checkpoints,trace
