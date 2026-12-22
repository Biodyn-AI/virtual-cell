"""Learn missing protein midranks via fractional labels on equal-mass intervals."""
import math
import torch
from torch import nn

from scripts.repeat_five_categorical import solve,correct
from scripts.repeat_five_rank import center
from scripts.repeat_percentile_learning import ranks


def bins(counts):
    """Allocate a measured tie uniformly over its exact interval of possible ranks."""
    values=counts.transpose(1,2).contiguous()
    ordered=values.sort(-1).values
    start=torch.searchsorted(ordered,values).transpose(1,2)[...,None]
    end=torch.searchsorted(ordered,values,right=True).transpose(1,2)[...,None]
    n=counts.shape[1]
    # Scale the integer ranks by 16 to locate the boundaries without rounding.
    edges=n*torch.arange(17,device=counts.device)
    length=(torch.minimum(16*end,edges[1:])-torch.maximum(16*start,edges[:-1])).clamp_min(0)
    target=length.to(counts.dtype)/(16*(end-start))
    mid=(start+end).squeeze(-1).to(counts.dtype)/(2*n)
    return target,mid


def balance(logits,iterations=None):
    """Preserve cell totals and impose equal average mass on each rank interval."""
    if logits.ndim!=4 or logits.shape[2:]!=(6,16) or logits.shape[1]==0:
        raise ValueError('Expected probabilities on sixteen bins of six markers')
    p=logits.softmax(-1)
    for _ in range(iterations if iterations is not None else 2048):
        p=p/p.sum(1,keepdim=True)
        p=p/p.sum(3,keepdim=True)
        if iterations is None and (p.mean(1)-1/16).abs().max()<=1.e-11:
            return p
    if iterations is None:
        raise ArithmeticError('Could not balance marginal rank probabilities')
    return p


def midpoints(p):
    centers=(torch.arange(16,dtype=p.dtype,device=p.device)+.5)/16.
    return p@centers


def criterion(logits,counts,weight):
    target,rank=bins(counts)
    p=balance(logits,6)
    mse=(midpoints(p)-rank).square().mean()
    entropy=-(target*p.clamp_min(1.e-30).log()).sum(-1).mean()
    return 16*mse+weight*entropy,mse,entropy


class Ordinal(nn.Module):
    def __init__(self):
        super().__init__()
        self.start=nn.Linear(45+96,96)
        self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(96),nn.Linear(96,128),
                                  nn.GELU(),nn.Linear(128,96)) for _ in range(3))
        self.pool=nn.Linear(192,96)
        self.norm=nn.LayerNorm(96)
        self.head=nn.Linear(96,96)
        self.maps=nn.Linear(96,32)
        self.log_gain=nn.Parameter(torch.full((6,1),math.log(4.)))

    def design(self,x,y,permutation=None):
        if (x.ndim!=3 or x.shape[1]<=128 or x.shape[2]!=5 or y.shape!=(len(x),128,6)):
            raise ValueError('Expected 128 references and visible data from each participant')
        summary=y.sort(1).values[:,7::8].flatten(1).log1p()/4.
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
        target,_=bins(y)
        if permutation is not None:
            target=target[torch.arange(len(x))[:,None],permutation]
        residual=target-initial[:,:128].softmax(-1)
        return a[:,:128],b[:,:128],a[:,128:],b[:,128:],residual.flatten(2),initial[:,128:]

    def forward(self,x,y):
        a,b,u,v,residual,prior=self.design(x,y)
        change=correct(a,b,u,v,residual).reshape_as(prior)
        return prior+self.log_gain.exp()*change


@torch.no_grad()
def estimate(model,panels,paired,*,permutation=None,check=False):
    """Use one cohort-level solve, keeping each query set at its native length."""
    if len(panels)!=len(paired):
        raise ValueError('Reference panel count mismatch')
    parts=[model.design(x[None],paired[i:i+1],None if permutation is None else permutation[i:i+1])
           for i,x in enumerate(panels)]
    a,b,u,v,r,prior=zip(*parts)
    a,b,r=map(torch.cat,(a,b,r))
    shared,private=solve(a,b,r,True,True)
    gap=None
    if check:
        design=torch.cat([a.flatten(0,1),torch.block_diag(*b)],dim=1)
        lhs=design.T@design+torch.eye(design.shape[1],dtype=design.dtype)
        direct=torch.linalg.solve(lhs,design.T@r.flatten(0,1))
        gap=float((direct-torch.cat([shared,private.flatten(0,1)])).abs().max())
    predictions=[]
    for i,base in enumerate(prior):
        delta=u[i][0]@shared+v[i][0]@private[i]
        predictions.append(base[0]+model.log_gain.exp()*delta.reshape_as(base[0]))
    return predictions,gap
