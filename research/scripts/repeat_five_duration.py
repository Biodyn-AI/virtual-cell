"""Adapt the later network layers using a fixed representation of every visible cell."""
from copy import deepcopy
from itertools import combinations

import numpy as np
import torch

from scripts.repeat_five_press import deleted
from scripts.repeat_five_rank import center
from scripts.repeat_five_shared import predict
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_percentile_projection import project

ENDS = (32,96,192,384)
METHODS = tuple(f'path_{n}' for n in ENDS)+tuple(f'update_{n}' for n in ENDS)+(
    'duration_equal','duration_shuffled','duration')


@torch.no_grad()
def encode(model, visible, queries):
    """Stop at the pooled representation. No measured target is an argument."""
    base = model.base
    features = []
    for x,q in zip(visible,queries,strict=True):
        panel = torch.cat((x,q))[None]
        mid,tie = ranks(panel)
        log = panel.log1p()
        mean = log.mean(1,keepdim=True)
        sd = log.std(1,keepdim=True).clamp_min(.15)
        shifted = log-mean
        fraction = (panel>0).to(panel.dtype).mean(1,keepdim=True)
        h = base.start(torch.cat((log/4,shifted,shifted/sd,center(shifted,2),mid*2-1,tie,
                                  mean.expand_as(panel)/4,sd.expand_as(panel),fraction.expand_as(panel)),2))
        h = h+base.blocks[0](h)
        h = h+base.pool(torch.cat((h.mean(1,keepdim=True),h.std(1,keepdim=True)),2))
        features.append(h[0,:128].clone())
    return torch.stack(features)


def retained(context, paired, block):
    if (context.shape[:2]!=(len(paired),128) or paired.shape!=(len(paired),128,6)
            or block not in (0,1,2,3,None)):
        raise ValueError('Require a full reference panel and a valid block')
    ids = torch.arange(128)
    if block is not None:
        ids = ids[ids//32!=block]
    return context[:,ids],paired[:,ids]


def objective(model, h, paired):
    base = model.base
    for layer in base.blocks[1:]:
        h = h+layer(h)
    h = base.norm(h)
    prior = base.end(h).sigmoid()
    error = ranks(paired)[0]-center(prior,1)-.5
    maps = [center(layer(h).tanh().reshape(*h.shape[:2],6,24).transpose(1,2),2)
            for layer in (model.shared,base.map)]
    return deleted(*maps,error).square().mean()


def train(prior, h, y, seed, *, ends=ENDS, period=8):
    if (len(h)<8 or h.shape[:2]!=y.shape[:2] or h.requires_grad or period<1 or len(ends)!=4
            or any(t%period or t<=s for s,t in zip((0,*ends[:-1]),ends,strict=True))):
        raise ValueError('Require eight people and four complete averaging periods')
    model = deepcopy(prior).float().train()
    for frozen in (model.base.start,model.base.blocks[0],model.base.pool):
        frozen.requires_grad_(False)
    people = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=4.e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,ends[-1],eta_min=4.e-6)
    snapshots = []
    done = 0
    for stop in ends:
        average = torch.optim.swa_utils.AveragedModel(model)
        for step in range(done,stop):
            ids = torch.randperm(len(h),generator=people)[:8]
            loss = objective(model,h[ids],y[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if (step+1)%period==0:
                average.update_parameters(model)
        snapshots.append(average.module.state_dict())
        done = stop
    return snapshots


@torch.inference_mode()
def predict_path(prior, states, x, y, queries, block):
    """Return one array per participant. Average seeds before projecting."""
    visible,paired = retained(x,y,block)
    panels = []
    for i,query in enumerate(queries):
        held = x[i,0:0] if block is None else x[i,32*block:32*(block+1)]
        panels.append(torch.cat([visible[i],held,query]).double())
    model = deepcopy(prior).double().eval()
    outputs = [[] for _ in panels]
    for state in states:
        model.load_state_dict(state)
        for group,values in zip(outputs,predict(model,panels,paired.double()),strict=True):
            cells = values if block is None else values[:32]
            group.append((center(cells,0)+.5).numpy())
    return [np.stack(group) for group in outputs]


def weights(differences, error):
    """Compare every face of the four-weight simplex including the zero update."""
    if differences.shape!=(*error.shape,4):
        raise ValueError('Require four increments per measured error')
    x = differences.reshape(-1,4)
    gram = x.T@x/len(x)+.00001*np.eye(4)
    product = x.T@error.ravel()/len(x)
    best = np.zeros(4)
    minimum = 0.
    for size in range(1,5):
        for active in combinations(range(4),size):
            ids = list(active)
            a = gram[np.ix_(ids,ids)]
            free = np.linalg.solve(a,product[ids])
            direction = np.linalg.solve(a,np.ones(size))
            boundary = free+direction*((1-free.sum())/direction.sum())
            for trial in (free,boundary):
                if trial.min()<-1.e-12 or trial.sum()>1+1.e-12:
                    continue
                v = np.zeros(4)
                v[ids] = trial.clip(0.)
                v /= max(1.,v.sum())
                cost = v@gram@v-2*v@product
                if cost<minimum:
                    minimum,best = cost,v
    return best


def contrasts(parent, baseline, path, chosen, shuffled):
    """Apply the change from the independent historical deletion predictor."""
    changes = path-baseline
    variants = [*path,*(project(parent+t) for t in changes)]
    for w in (np.full(4,.25),shuffled,chosen):
        variants.append(project(parent+np.einsum('k,kij->ij',w,changes)))
    return dict(zip(METHODS,variants,strict=True))
