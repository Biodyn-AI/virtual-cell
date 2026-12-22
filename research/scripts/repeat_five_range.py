"""Matched source training with changes in assay depth and marker recovery."""
import hashlib

import numpy as np
import torch

from scripts.repeat_five_context import sample
from scripts.repeat_five_shared import simulate
from scripts.repeat_percentile_learning import ranks


def measure(counts, rate, ambient):
    """Use thinning below one and additional counts above one, with independent background."""
    kept = torch.binomial(counts,rate.clamp_max(1.).expand_as(counts))
    return kept+torch.poisson(counts*(rate-1.).clamp_min(0.)+ambient)


def perturb(x, y, step, seed, mode):
    if mode not in ('narrow','wide'):
        raise ValueError('Unknown measurement regime')
    # Both arms must see the same specimens on the next step, however much
    # randomness the two count simulators consume on this one.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if mode=='narrow':
            return simulate(x,y,step)
        if step%3==0:
            return x,y
        group = 4*torch.rand(1)-2+1.35*torch.randn(1,1,11)
        rate = (group+.25*torch.randn(len(x),1,11)).clamp(-4.,3.).exp()
        background = 0.
        if step%3==2:
            depth = (.4*torch.randn(*x.shape[:2],1)).exp().clamp_max(3.)
            rate = rate*depth
            background = (1.1*torch.randn(1,1,11)-1.).clamp(-4.,2.).exp()*depth
        counts = measure(torch.cat((x,y),dim=-1),rate,background)
        return counts[:,:,:5],counts[:,:,5:]


def train(model, x, y, site, mass, owners, seed, mode, *, steps=3200, tail=1200,
          every=40, trace=None, progress=None):
    if tail<every or tail>steps or every<1 or tail%every or steps%every:
        raise ValueError('Require complete averaging windows')
    choices = [np.flatnonzero(owners==i) for i in range(len(site))]
    torch.manual_seed(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.00015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00001)
    average = torch.optim.swa_utils.AveragedModel(model)
    visible, hidden = (torch.as_tensor(z,dtype=torch.float32) for z in (x,y))
    for step in range(steps):
        ids = sample(site,mass,owners,choices)[:,None]
        order = torch.rand(8,256).argsort(1)
        draw = torch.randint(2**31-1,())
        if trace is not None:
            proof = hashlib.sha256()
            for item in (ids,order,draw):
                proof.update(item.contiguous().numpy().tobytes())
            trace.append(proof.hexdigest())
        observed,outcome = perturb(visible[ids,order],hidden[ids,order],step,draw.item(),mode)
        target = ranks(outcome[:,128:])[0]
        estimate,prior = model(observed,outcome[:,:128])
        loss = (estimate-target).square().mean()+.25*(prior-target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step>=steps-tail and (step+1)%every==0:
            average.update_parameters(model)
        if progress is not None and (step+1)%400==0:
            progress(step+1)
    return average.module.state_dict()
