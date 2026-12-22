"""Predict ranks with repeated residual fits across ordinal thresholds."""
from copy import deepcopy
import hashlib

import torch
from torch import nn

from scripts.repeat_five_categorical import solve
from scripts.repeat_five_ordinal import Ordinal,bins
from scripts.repeat_five_rank import center
from scripts.repeat_five_rerank import objective
from scripts.repeat_percentile_learning import ranks

DIRECT=('cumulative_one','cumulative_plain','cumulative_source','cumulative_direct')
METHODS=DIRECT+('cumulative_fit_one','cumulative_fit_plain','cumulative_fit_source','cumulative')


def kernel():
    """The squared discrepancy over all cuts is a quadratic form in bin errors."""
    cuts=torch.triu(torch.ones(16,16,dtype=torch.float64))[:,:15]
    cuts=cuts-cuts.mean(0)
    gram=cuts@cuts.T
    return gram/torch.linalg.eigvalsh(gram)[-1]


class Cumulative(Ordinal):
    def __init__(self,smooth=True):
        super().__init__()
        self.smooth=smooth
        self.gate=nn.Parameter(torch.zeros(3,6,1),requires_grad=smooth)
        self.damping=nn.Parameter(torch.zeros(2,6,1))
        self.register_buffer('kernel',kernel(),persistent=False)

    def initial(self,x,y):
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
        h = self.start(torch.cat((log/4,shifted,shifted/sd,center(shifted,2),mid*2-1,tie,
                                  mean.expand_as(x)/4,sd.expand_as(x),fraction.expand_as(x),
                                  summary[:,None].expand(-1,x.size(1),-1)),2))
        h = h+self.blocks[0](h)
        h = h+self.pool(torch.cat([h.mean(1,keepdim=True),h.std(1,keepdim=True)],2))
        for layer in self.blocks[1:]:
            h = h+layer(h)
        h = self.norm(h)
        a,b=(.25*self.maps(h).tanh()).chunk(2,dim=2)
        initial=.3*self.head(h).reshape(len(x),x.shape[1],6,16)
        return a,b,initial,bins(y)[0]

    def update(self,a,b,initial,labels,steps):
        if steps not in (1,2,3):
            raise ValueError('Require one to three complete fits')
        common=a.new_zeros(a.shape[-1],96)
        private=b.new_zeros(len(b),b.shape[-1],96)
        history=[]
        for i in range(steps):
            change=(a@common+b@private).reshape_as(initial)
            error=labels-(initial+change).softmax(-1)
            if self.smooth:
                error=error+self.gate[i].sigmoid()*(error@self.kernel.to(error)-error)
            response=change+self.log_gain.exp()*error
            first,second=solve(a,b,response.flatten(2),True,True)
            rate=1. if i==0 else self.damping[i-1].sigmoid().expand(6,16).reshape(96)
            common=common+rate*(first-common)
            private=private+rate*(second-private)
            history.append((common,private))
        return common,private,history

    def forward(self,x,y,steps=3):
        n=y.size(1)
        a,b,initial,labels=self.initial(x,y)
        common,private,_=self.update(a[:,:n],b[:,:n],initial[:,:n],labels,steps)
        prior=initial[:,n:]
        return prior+(a[:,n:]@common+b[:,n:]@private).reshape_as(prior)


def replay(model,a,b,initial,labels,history):
    """Independently use prefix sums, then solve the unreduced block system."""
    design=torch.cat([a.flatten(0,1),torch.block_diag(*b)],dim=1)
    system=design.T@design+torch.eye(design.shape[1],dtype=design.dtype)
    theta=design.new_zeros(design.shape[1],96)
    maximum=0.
    cuts=torch.arange(1,16,dtype=design.dtype)
    contrasts=(torch.arange(16)[:,None]<cuts).to(design.dtype)-cuts/16.
    norm=torch.linalg.svdvals(contrasts)[0]**2
    for i,(common,private) in enumerate(history):
        shift=design@theta
        p=(initial.flatten(0,1)+shift.view(-1,6,16)).softmax(-1)
        error=labels.flatten(0,1)-p
        if model.smooth:
            summed=error.cumsum(-1)[...,:15]
            smooth=summed@contrasts.T/norm
            maximum=max(maximum,float((smooth-error@model.kernel).abs().max()))
            g=model.gate[i].sigmoid()
            error=(1-g)*error+g*smooth
        fit=torch.linalg.solve(system,design.T@(shift+(model.log_gain.exp()*error).flatten(1)))
        rate=1. if not i else model.damping[i-1].sigmoid().repeat_interleave(16)
        theta=(1-rate)*theta+rate*fit
        maximum=max(maximum,float((theta-torch.cat([common,private.flatten(0,1)])).abs().max()))
    return maximum


@torch.no_grad()
def estimate(model,panels,paired,*,steps=3,check=False):
    """Fit once per cohort with separate query lengths and no padded cells."""
    n=paired.size(1)
    parts=[model.initial(x[None],y[None]) for x,y in zip(panels,paired,strict=True)]
    reference=tuple(torch.cat([v[:,:n] for v in group]) for group in zip(*parts))
    common,private,history=model.update(*reference,steps)
    gap=replay(model,*reference,history) if check else None
    predictions=[]
    for i,(a,b,prior,_) in enumerate(parts):
        change=a[0,n:]@common+b[0,n:]@private[i]
        predictions.append(prior[0,n:]+change.reshape(-1,6,16))
    return predictions,gap


def adapt(original,x,y,seed,steps=128):
    """Reuse the participant and cell draws of study 482."""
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
        loss=objective(logits,measured[:,96:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        stamp=hashlib.sha256(ids.numpy().tobytes()+order.numpy().tobytes()).hexdigest()
        trace.append((stamp,loss.item()))
    return model.state_dict(),trace
