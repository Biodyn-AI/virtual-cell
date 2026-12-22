"""Use query error in source experiments to learn a shared ridge penalty across proteins."""
from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch import nn

from scripts.repeat_five_context import sample
from scripts.repeat_five_range import perturb
from scripts.repeat_five_shared import apply
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_percentile_projection import project

METHODS = ('coupled_block','coupled_cut','coupled_flipped','coupled_matched',
           'coupled_split','coupled_press','coupled_direct','coupled_mean','coupled')


class Coupling(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(144,144))


def penalty(w, markers, *, independent=False):
    """The positive floor keeps the solution unique even for a singular transformation."""
    eye = torch.eye(len(w),dtype=w.dtype,device=w.device)
    if independent:
        indices = torch.arange(len(w),device=w.device)//(len(w)//markers)
        w = w*(indices[:,None]==indices)
    factor = eye+w
    return .25*eye+.75*(factor.T@factor)


def penalties(w, control):
    full = penalty(w,6)
    indices = torch.arange(144,device=w.device)//24
    signs = 1-2*(indices%2)
    return (torch.eye(144,dtype=w.dtype,device=w.device),full,
            penalty(control,6,independent=True),full*(indices[:,None]==indices),
            full*signs[:,None]*signs)


def reduce_personal(shared, local, residual):
    """Eliminate each person's coefficients once for all choices of shared penalty."""
    eye = torch.eye(local.size(-1),dtype=local.dtype,device=local.device)
    transposed = local.transpose(-1,-2)
    terms = torch.cat((residual.transpose(1,2).unsqueeze(-1),shared),dim=-1)
    personal = torch.linalg.solve(transposed@local+eye,transposed@terms)
    # Before the penalty is added, marker blocks are independent.
    reduced = (shared.transpose(-1,-2)@(terms-local@personal)).sum(0)
    gram = torch.block_diag(*reduced[:,:,1:])
    return gram,reduced[:,:,0],personal


def solve_shared(blocks, p):
    gram,rhs,personal = blocks
    common = torch.linalg.solve(gram+p,rhs.flatten()).reshape_as(rhs)
    local = personal[:,:,:,0]-(personal[:,:,:,1:]@common.unsqueeze(-1)).squeeze(-1)
    return common,local


@torch.inference_mode()
def estimate(model, panels, paired, options):
    """Pair only the reference rows. The number of queries varies across people."""
    designs = [model.design(x[None],y[None]) for x,y in zip(panels,paired,strict=True)]
    reference,errors,query,prior = zip(*designs)
    maps = [torch.cat(items) for items in zip(*reference,strict=True)]
    blocks = reduce_personal(*maps,torch.cat(errors))
    forecasts = [[] for _ in panels]
    for p in options:
        common,local = solve_shared(blocks,p)
        for group,q,start,w in zip(forecasts,query,prior,local,strict=True):
            group.append((start+apply(*q,common,w[None]))[0])
    return [torch.stack(items) for items in forecasts]


def train(model, x, y, site, mass, owners, seed, *, steps=4800, tail=1600, every=40, progress=None):
    if tail<every or tail>steps or every<1 or tail%every or steps%every:
        raise ValueError('Require complete averaging periods')
    choices = [np.flatnonzero(owners==i) for i in range(len(site))]
    torch.manual_seed(seed)
    net = Coupling()
    branches = []
    for branch in net,deepcopy(net):
        opt = torch.optim.AdamW(branch.parameters(),lr=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
        branches.append((branch,opt,schedule,torch.optim.swa_utils.AveragedModel(branch)))
    torch.manual_seed(seed-1100)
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
            reference,residual,query,prior = model.design(observed,paired)
            blocks = reduce_personal(*reference,residual)
        losses = []
        for j,(branch,opt,schedule,average) in enumerate(branches):
            p = penalty(branch.w,6,independent=j==1)
            prediction = prior+apply(*query,*solve_shared(blocks,p))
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
        raise ValueError('Require three receiving networks, two seeds and five penalties')
    merged = np.array([[project(p) for p in arm] for arm in predictions.mean(1)])
    differences = merged[:,1:]-merged[:,:1]
    changes = differences.mean(0)
    controls = [project(parent+v) for v in changes[1:]]
    controls += [project(parent+v) for v in differences[:,0]]
    estimates = controls+[merged[0,1],project(merged[:,1].mean(0)),project(parent+changes[0])]
    return dict(zip(METHODS,estimates,strict=True))
