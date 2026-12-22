"""Direct conditional forecasts of the 64 joint marker categories on five inputs."""
from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_five_context import sample
from scripts.repeat_five_range import perturb
from scripts.repeat_five_rank import center
from scripts.repeat_pattern_target import BITS
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_surface_network import GRID

LEVELS = (1,2,6)
METHODS = ('binary_net','pair_net','prior_net','personal_net','cohort_net','shuffled_net',
           'network_product','categorical')


def classify(paired,counts):
    if paired.ndim!=3 or paired.shape[1:]!=(128,6) or counts.shape[0]!=len(paired) or counts.shape[2]!=6:
        raise ValueError('Require 128 paired examples and six markers')
    grid = torch.as_tensor(GRID[:-1],device=paired.device)
    middle = paired.kthvalue(64,dim=1).values
    cut = grid[(middle[:,:,None]-grid).abs().argmin(2)]
    codes = ((counts>cut[:,None]).long()*(1 << torch.arange(6,device=counts.device))).sum(2)
    return cut,codes


def solve(a,b,r,shared,local):
    """Eliminate separate participant blocks before pooling sufficient statistics."""
    eye = torch.eye(b.shape[2],dtype=b.dtype,device=b.device)
    if not shared:
        a = torch.zeros_like(a)
    if not local:
        b = torch.zeros_like(b)
    rhs = torch.cat([r,a],2)
    bt = b.transpose(1,2)
    partial = torch.linalg.solve(bt@b+eye,bt@rhs)
    adjusted = (a.transpose(1,2)@(rhs-b@partial)).sum(0)
    k = r.size(2)
    common = torch.linalg.solve(adjusted[:,k:]+eye,adjusted[:,:k])
    return common,partial[:,:,:k]-partial[:,:,k:]@common


def correct(a,b,u,v,r,shared=True,local=True):
    common,private = solve(a,b,r,shared,local)
    return u@common+v@private


class Conditional(nn.Module):
    """A sign-product model with shared and participant-specific reference adjustments."""

    def __init__(self):
        super().__init__()
        order = BITS[1:].sum(1)
        self.register_buffer('order',torch.tensor(order,dtype=torch.int64))
        self.register_buffer('basis',torch.tensor(1.-2.*((BITS@BITS[1:].T)%2),dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(np.select([order==1,order==2],[.3,.1],.04),
                                                  dtype=torch.float32))
        self.log_gain = nn.Parameter(torch.tensor(np.select([order==1,order==2],[.75,.35],.15),
                                                  dtype=torch.float32).log())
        self.start = nn.Linear(45+6+21,96)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(96),nn.Linear(96,128),
                                    nn.GELU(),nn.Linear(128,96)) for _ in range(3))
        self.pool = nn.Linear(192,96)
        self.norm = nn.LayerNorm(96)
        self.head = nn.Linear(96,63)
        self.maps = nn.Linear(96,32)

    def design(self,x,y,limit,permutation=None):
        if limit not in LEVELS or x.shape[1]<=128 or x.shape[2]!=5:
            raise ValueError('Invalid order or visible cells')
        cut,labels = classify(y,y)
        signs = self.basis[labels]
        summary = torch.cat([cut.to(x.dtype).log1p()/4,signs[:,:,self.order<=2].mean(1)],1)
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
        # With one pseudocount on both sides, the mean sign equals sum(signs)/130.
        # Its inverse hyperbolic tangent is half the log odds in this sign convention.
        intercept = torch.atanh(signs.sum(1,keepdim=True)/130.)*(self.order==1)
        mask = self.order<=limit
        initial = (self.scale*self.head(h)+intercept)*mask
        a,b = (.25*self.maps(h).tanh()).chunk(2,dim=2)
        expected = (initial[:,:128]@self.basis.T).softmax(-1)@self.basis
        if permutation is not None:
            signs = signs[torch.arange(len(x))[:,None],permutation]
        residual = (signs-expected)*mask
        return a[:,:128],b[:,:128],a[:,128:],b[:,128:],residual,initial[:,128:]

    def forward(self,x,y,limit):
        a,b,u,v,r,initial = self.design(x,y,limit)
        return (initial+correct(a,b,u,v,r)*self.log_gain.exp())@self.basis.T


@torch.no_grad()
def predict(net,panels,paired,limit,*,shared=True,local=True,permutation=None,check=False):
    """Fit together using all references without padding unequal numbers of queries."""
    parts = [net.design(x[None],paired[i:i+1],limit,None if permutation is None else permutation[i:i+1])
             for i,x in enumerate(panels)]
    a,b,u,v,r,prior = zip(*parts)
    a,b,r = map(torch.cat,(a,b,r))
    common,private = solve(a,b,r,shared,local)
    gap = None
    if check:
        design = torch.cat([a.flatten(0,1)*shared,torch.block_diag(*b)*local],1)
        eye = torch.eye(design.shape[1],dtype=design.dtype)
        direct = torch.linalg.solve(design.T@design+eye,design.T@r.flatten(0,1))
        gap = (torch.cat([common,private.flatten(0,1)])-direct).abs().max().item()
    logits = []
    for i,base in enumerate(prior):
        delta = u[i][0]@common+v[i][0]@private[i]
        logits.append((base[0]+delta*net.log_gain.exp())@net.basis.T)
    return logits,gap


def train(x,y,site,mass,owners,seed,*,steps=4800,tail=1600,every=40,progress=None):
    if not every<=tail<=steps or steps%every or tail%every:
        raise ValueError('Require complete averaging periods')
    choices = [np.flatnonzero(owners==i) for i in range(len(site))]
    torch.manual_seed(seed)
    template = Conditional()
    branches = []
    for order in LEVELS:
        model = deepcopy(template)
        opt = torch.optim.AdamW(model.parameters(),lr=.0004)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00001)
        branches.append((model,order,opt,schedule,torch.optim.swa_utils.AveragedModel(model)))
    # Draw exactly the source episodes of the earlier adaptation comparison.
    torch.manual_seed(seed-3100)
    visible,hidden = (torch.as_tensor(z,dtype=torch.float32) for z in (x,y))
    trace = []
    for step in range(steps):
        ids = sample(site,mass,owners,choices)[:,None]
        order = torch.rand(8,256).argsort(1)
        draw = torch.randint(2**31-1,())
        proof = hashlib.sha256()
        for item in ids,order,draw:
            proof.update(item.contiguous().numpy().tobytes())
        observed,outcome = perturb(visible[ids,order],hidden[ids,order],step,
                                   draw.item(),'wide' if step%2 else 'narrow')
        paired = outcome[:,:128]
        _,target = classify(paired,outcome[:,128:])
        losses = []
        for model,limit,opt,schedule,average in branches:
            opt.zero_grad(set_to_none=True)
            logits = model(observed,paired,limit)
            log_prob = F.log_softmax(logits,dim=2)
            nll = -log_prob.gather(2,target[:,:,None]).mean()
            brier = (log_prob.exp()-F.one_hot(target,64)).square().sum(2).mean()
            loss = nll+2.*brier
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step+1>steps-tail and (step+1)%every==0:
                average.update_parameters(model)
            losses.append(loss.item())
        trace.append([proof.hexdigest(),*losses])
        if progress and (step+1)%200==0:
            progress(step+1)
    return [v[-1].module.state_dict() for v in branches],trace
