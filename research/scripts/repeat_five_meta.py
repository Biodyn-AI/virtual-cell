"""Train an initialization through two differentiable reference-only updates."""
from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from scripts.repeat_five_context import sample
from scripts.repeat_five_press import objective
from scripts.repeat_five_range import perturb
from scripts.repeat_percentile_learning import ranks

METHODS = ('meta_initial', 'meta_one', 'meta_two', 'meta_four', 'meta_permuted',
           'ordinary_initial', 'ordinary_two', 'meta_control', 'meta_start',
           'meta_short', 'meta_long', 'meta_shuffled', 'meta')


class ReferenceLoss(nn.Module):
    """Expose the existing deletion objective to functional_call."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, y):
        return objective(self.model,x,y,'press')


def adapt(model, x, y, steps, *, learn=False):
    """Retain the gradient graph only when optimizing the initial weights."""
    if steps<0 or x.shape[:2]!=y.shape[:2]:
        raise ValueError('Updates can see paired cells only')
    loss = ReferenceLoss(model)
    params = dict(model.named_parameters())
    for _ in range(steps):
        wrapped = {'model.'+k:v for k,v in params.items()}
        error = functional_call(loss,wrapped,(x,y),strict=True)
        gradients = torch.autograd.grad(error,tuple(params.values()),create_graph=learn)
        updated = {}
        for (k,v),g in zip(params.items(),gradients,strict=True):
            new = v-.0008*g/(g.square().mean()+1.e-14).sqrt()
            updated[k] = new if learn else new.detach().requires_grad_()
        params = updated
    return params


def train(model, x, y, site, mass, owners, seed, *, steps=4800, tail=1600, every=40, progress=None):
    if tail<every or tail>steps or every<1 or tail%every or steps%every:
        raise ValueError('Require complete averaging periods')
    choices = [np.flatnonzero(owners==i) for i in range(len(site))]
    branches = []
    for updates in (2,0):
        net = deepcopy(model).float().train()
        opt = torch.optim.AdamW(net.parameters(),lr=.0001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000005)
        branches.append((net,updates,opt,schedule,torch.optim.swa_utils.AveragedModel(net)))
    # Replay the source episodes and independent count perturbations of study 396.
    torch.manual_seed(seed-1900)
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
        target = ranks(outcome[:,128:])[0]
        losses = []
        for net,updates,opt,schedule,average in branches:
            opt.zero_grad(set_to_none=True)
            params = adapt(net,observed[:,:128],paired,updates,learn=True)
            pred = functional_call(net,params,(observed,paired),strict=True)[0]
            loss = (pred-target).square().mean()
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
    return [v[-1].module.state_dict() for v in branches],trace


def fits(grams, exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    g = np.mean([m for k,m in grams.items() if k!=exclude],axis=0)
    if g.shape!=(99,99) or not np.isfinite(g).all():
        raise ValueError('Require 98 columns and one target')
    penalty = np.full(98,.0001)
    penalty[np.r_[:54,68:81,91:98]] = .00001
    weights = {}
    groups = ([96,97],[91],[91,92],[91,94],[91,95],[91,93])
    for key,extra in zip(METHODS[7:],groups,strict=True):
        ids = np.r_[:91,extra]
        w = np.zeros(98)
        w[ids] = np.linalg.solve(g[np.ix_(ids,ids)]+np.diag(penalty[ids]),g[ids,-1])
        weights[key] = w
    return weights
