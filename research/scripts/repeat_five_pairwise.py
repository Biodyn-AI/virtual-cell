"""Translate within-person ordering probabilities to midranks with symmetric ties."""
from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from scripts.repeat_five_context import sample
from scripts.repeat_five_meta import adapt
from scripts.repeat_five_range import perturb
from scripts.repeat_five_shared import solve, apply
from scripts.repeat_percentile_learning import ranks

TRAIN = ('fixed','rank','residual','pair')
ARMS = TRAIN[:-1]+('remove','initial','shuffle','pair')
DIRECT = tuple('order_'+k for k in ARMS)
FITTED = tuple('pairwise_'+k for k in ARMS[:-1])+('pairwise',)


def head():
    model = nn.Sequential(nn.Linear(114,64),nn.SiLU(),nn.Linear(64,12))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def outcomes(y):
    a = y.transpose(1,2)
    return (a[...,None]>a[...,None,:]).to(y.dtype)+.5*(a[...,None]==a[...,None,:]).to(y.dtype)


def parameters(r,h,key):
    if key not in ('pair','fixed','rank'):
        raise ValueError('Unknown pairwise estimator')
    mu = (4*(r-.5)+h[:,:,:6]).transpose(1,2)
    scale2 = torch.ones_like(mu) if key=='fixed' else torch.exp(3*h[:,:,6:].tanh()).transpose(1,2)
    return mu,scale2


def logits(mu,scale2,block):
    size = ((scale2[:,:,block,None]+scale2[:,:,None,:])*.5).sqrt()
    return (mu[:,:,block,None]-mu[:,:,None,:])/size


def residual(r,h):
    u = h[:,:,:6]
    return r+.25*(u-u.mean(1,keepdim=True))


def expected(r,h,key,chunk=128):
    if key=='residual':
        return residual(r,h)
    mu,scale2 = parameters(r,h,key)
    parts = [logits(mu,scale2,slice(j,j+chunk)).sigmoid().mean(-1)
             for j in range(0,r.size(1),chunk)]
    return torch.cat(parts,dim=2).transpose(1,2)


def objective(r,h,labels,key):
    target = labels.mean(-1)
    if key=='residual':
        return (residual(r,h).transpose(1,2)-target).square().mean()
    z = logits(*parameters(r,h,key),slice(None))
    mse = (z.sigmoid().mean(-1)-target).square().mean()
    return mse if key=='rank' else mse+.1*F.binary_cross_entropy_with_logits(z,labels)


def pack(hidden,forecast,prior,y):
    tie = ranks(y)[1].mean(1,keepdim=True).expand_as(prior)
    return torch.cat((hidden[:,y.size(1):],4*(forecast-.5),4*(prior-.5),tie),dim=-1),forecast


def batch(net,x,y):
    """Use a functional reference update, keeping the archived parameters immutable."""
    params = adapt(net,x[:,:y.size(1)],y,2)
    hidden = []
    hook = net.base.end.register_forward_pre_hook(lambda module,args:hidden.append(args[0]))
    try:
        with torch.no_grad():
            pred,prior = functional_call(net,params,(x,y),strict=True)
            return pack(hidden[0],pred,prior,y)
    finally:
        hook.remove()


def features(net,panels,y,steps=2):
    if len(panels)!=len(y) or y.shape[1:]!=(128,6) or any(x.shape[0]<=128 for x in panels):
        raise ValueError('Require 128 paired examples and nonempty queries for each person')
    params = adapt(net,torch.stack([x[:128] for x in panels]),y,steps)
    local = deepcopy(net)
    local.load_state_dict(params)
    hidden = []
    hook = local.base.end.register_forward_pre_hook(lambda module,args:hidden.append(args[0]))
    try:
        with torch.no_grad():
            designs = [local.design(x[None],v[None]) for x,v in zip(panels,y,strict=True)]
            ref,errors,query,prior = zip(*designs)
            a,b = [torch.cat(z) for z in zip(*ref)]
            shared,weights = solve(a,b,torch.cat(errors))
            feature_rows = []
            for h,q,p,w,v in zip(hidden,query,prior,weights,y,strict=True):
                value = p+apply(*q,shared,w[None])
                f,r = pack(h,value,p,v[None])
                feature_rows.append((f[0],r[0]))
            return feature_rows
    finally:
        hook.remove()


def train(model, x, y, site, mass, owners, seed, *, steps=3200, tail=1200, every=40, progress=None):
    if tail<every or tail>steps or every<1 or tail%every or steps%every:
        raise ValueError('Require complete averaging periods')
    choices = [np.flatnonzero(owners==i) for i in range(len(site))]
    torch.manual_seed(seed)
    template = head()
    branches = []
    for key in TRAIN:
        net = deepcopy(template).float().train()
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
        branches.append((net,key,opt,schedule,torch.optim.swa_utils.AveragedModel(net)))
    # Replay the source episodes and independent count perturbations of study 396.
    torch.manual_seed(seed-3900)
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
        target = outcomes(outcome[:,128:])
        features,initial = batch(model,observed,paired)
        losses = []
        for net,key,opt,schedule,average in branches:
            opt.zero_grad(set_to_none=True)
            loss = objective(initial,net(features),target,key)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step>=steps-tail and (step+1)%every==0:
                average.update_parameters(net)
            losses.append(loss.item())
        trace.append((proof.hexdigest(),*losses))
        if progress is not None and (step+1)%100==0:
            progress(step+1)
    return {v[1]:v[-1].module.state_dict() for v in branches},trace
