"""Learn per-cell second moments, then fit the two ridge maps with weighted references."""
import hashlib

import numpy as np
import torch
from torch import nn

from scripts.repeat_five_context import Context, sample
from scripts.repeat_five_range import perturb
from scripts.repeat_five_shared import solve, apply
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_percentile_projection import project

METHODS = ('precision_inverse','precision_reversed','precision_shuffled','precision_matched',
           'precision_split','precision_press','precision_pooled','precision_direct','precision')


class Noise(nn.Module):
    """Estimate squared prediction error from visible features alone."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Linear(64,6))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, hidden):
        return .002+.248*(self.layers(hidden)-1).sigmoid()


def weighted(shared, local, residual, weights):
    if (weights.shape != residual.shape or not torch.isfinite(weights).all()
            or torch.any(weights<=0)):
        raise ValueError('Require positive finite weights per reference and marker')
    w = weights/weights.mean(1,keepdim=True)
    # Eliminate a separate intercept for each person and marker before penalizing slopes.
    def transform(design, mass):
        return (design-(design*mass).mean(2,keepdim=True))*mass.sqrt()
    features = w.transpose(1,2).unsqueeze(-1)
    response = (residual-(residual*w).mean(1,keepdim=True))*w.sqrt()
    return solve(transform(shared,features),transform(local,features),response)


@torch.inference_mode()
def estimate(model, panels, paired, source, net, permutation):
    """Derive weights once from the matched encoder, including for other receiving fits."""
    moments = [net(source.encode(x[None]))[0] for x in panels]
    v = torch.stack([p[:128] for p in moments])
    precision = v.rsqrt()
    shuffled = precision[torch.arange(len(v))[:,None],permutation]
    terms = [torch.ones_like(v),precision,v.reciprocal(),v.sqrt(),shuffled,
             v.mean(-1,keepdim=True).rsqrt().expand_as(v)]
    blocks = [model.design(x[None],y[None]) for x,y in zip(panels,paired,strict=True)]
    reference,errors,query,initial = zip(*blocks)
    maps = [torch.cat(items) for items in zip(*reference,strict=True)]
    residual = torch.cat(errors)
    predictions = [[] for _ in panels]
    for weights in terms:
        common,individual = weighted(*maps,residual,weights)
        for group,q,start,w in zip(predictions,query,initial,individual,strict=True):
            group.append((start+apply(*q,common,w[None]))[0])
    return [torch.stack(items) for items in predictions],moments


def train(model, x, y, site, mass, owners, seed, *, steps=4800, tail=1600, every=40, progress=None):
    if tail<every or tail>steps or every<1 or tail%every or steps%every:
        raise ValueError('Require complete averaging periods')
    choices = [np.flatnonzero(owners==i) for i in range(len(site))]
    source = Context(model).eval()
    torch.manual_seed(seed)
    net = Noise()
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
    average = torch.optim.swa_utils.AveragedModel(net)
    # Replay the study 396 source episodes exactly, after the new initialization.
    torch.manual_seed(seed-300)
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
            h = source.encode(observed)
            reference,residual,query,initial = source.design(h,paired)
            prediction = initial+apply(*query,*solve(*reference,residual))
            squared = (prediction-target).square()
        variance = net(h[:,128:])
        loss = (variance.log()+squared/variance).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step>=steps-tail and (step+1)%every==0:
            average.update_parameters(net)
        trace.append((proof.hexdigest(),loss.item()))
        if progress is not None and (step+1)%100==0:
            progress(step+1)
    return [average.module.state_dict()],trace


def combine(parent, predictions):
    if predictions.shape!=(3,2,6,*parent.shape):
        raise ValueError('Require three training rules, two seeds and six weighting choices')
    merged = np.stack([[project(p) for p in row] for row in predictions.mean(1)])
    delta = merged[:,1:]-merged[:,[0]]
    updates = [*delta.mean(0)[1:4],*delta[:,0],delta[:,4].mean(0)]
    forecasts = [project(parent+u) for u in updates]
    forecasts.extend((merged[:,1].mean(0),project(parent+delta[:,0].mean(0))))
    return dict(zip(METHODS,forecasts,strict=True))
