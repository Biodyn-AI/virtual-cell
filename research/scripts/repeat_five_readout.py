"""Learn a cell-specific adjustment to the measured response of a frozen ridge model."""
from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch import nn

from scripts.repeat_five_context import sample
from scripts.repeat_five_range import perturb
from scripts.repeat_five_rank import center
from scripts.repeat_five_shared import solve, apply
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_percentile_projection import project

METHODS = ('readout_ranks','readout_masked','readout_shuffled','readout_matched',
           'readout_split','readout_press','readout_direct','readout_start','readout')


def features(visible, paired, residual):
    """Expose the reference count magnitudes only in the final twelve columns."""
    mid,tie = ranks(paired)
    prior = mid-.5-residual
    log = paired.log1p()
    z = center(log,1)/log.std(1,keepdim=True).clamp_min(.15)
    return torch.cat((visible.log1p()/4,ranks(visible)[0]*2-1,mid*2-1,tie,
                      4*prior,4*residual,log/4,z),dim=-1)


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(46,64),nn.GELU(),nn.Linear(64,64),
                                    nn.GELU(),nn.Linear(64,6))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, inputs, counts=True):
        if not counts:
            inputs = inputs.clone()
            inputs[...,34:] = 0.
        return .25*center(self.layers(inputs).tanh(),1)


def influence(reference, query, residual):
    return apply(*query,*solve(*reference,residual))


@torch.inference_mode()
def estimate(model, panels, paired, network, control, permutation):
    """Issue a cohort together, preserving the original number of queries per person."""
    blocks = [model.design(x[None],y[None]) for x,y in zip(panels,paired,strict=True)]
    reference,errors,query,initial = zip(*blocks)
    maps = [torch.cat(items) for items in zip(*reference,strict=True)]
    residual = torch.cat(errors)
    x = torch.stack([p[:128] for p in panels])
    inputs = features(x,paired,residual)
    delta = network(inputs)
    shuffled = delta[torch.arange(len(x))[:,None],permutation]
    terms = [residual,residual+delta,residual+control(inputs,False),
             residual+network(inputs,False),residual+shuffled]
    predictions = [[] for _ in panels]
    for response in terms:
        common,individual = solve(*maps,response)
        for group,q,start,w in zip(predictions,query,initial,individual,strict=True):
            group.append((start+apply(*q,common,w[None]))[0])
    return [torch.stack(items) for items in predictions],delta


def train(model, x, y, site, mass, owners, seed, *, steps=4800, tail=1600, every=40, progress=None):
    if tail<every or tail>steps or every<1 or tail%every or steps%every:
        raise ValueError('Require complete averaging periods')
    choices = [np.flatnonzero(owners==i) for i in range(len(site))]
    torch.manual_seed(seed)
    net = Response()
    branches = []
    for branch in net,deepcopy(net):
        opt = torch.optim.AdamW(branch.parameters(),lr=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
        branches.append((branch,opt,schedule,torch.optim.swa_utils.AveragedModel(branch)))
    torch.manual_seed(seed)
    model.eval()
    visible,hidden = (torch.as_tensor(z,dtype=torch.float32) for z in (x,y))
    trace = []
    for step in range(steps):
        with torch.no_grad():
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
            reference,residual,query,initial = model.design(observed,paired)
            inputs = features(observed[:,:128],paired,residual)
        losses = []
        for j,(branch,opt,schedule,average) in enumerate(branches):
            response = residual+branch(inputs,j==0)
            prediction = initial+influence(reference,query,response)
            loss = (prediction-target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(branch.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step>=steps-tail and (step+1)%every==0:
                average.update_parameters(branch)
            losses.append(loss.item())
        trace.append((proof.hexdigest(),*losses))
        if progress is not None and (step+1)%100==0:
            progress(step+1)
    return [v[-1].module.state_dict() for v in branches],trace


def combine(parent, predictions):
    if predictions.shape!=(3,2,5,*parent.shape):
        raise ValueError('Require three training rules, two seeds and five response choices')
    merged = np.stack([[project(p) for p in row] for row in predictions.mean(1)])
    delta = merged[:,1:]-merged[:,[0]]
    updates = [*delta.mean(0)[1:],*delta[:,0]]
    forecasts = [project(parent+u) for u in updates]
    forecasts.extend((merged[:,1].mean(0),merged[:,0].mean(0),project(parent+delta[:,0].mean(0))))
    return dict(zip(METHODS,forecasts,strict=True))
