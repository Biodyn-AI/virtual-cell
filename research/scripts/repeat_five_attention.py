"""Learn which reference measurements to retrieve for each missing protein profile."""
from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch import nn

from scripts.repeat_five_context import Context, sample
from scripts.repeat_five_range import perturb
from scripts.repeat_five_rank import center
from scripts.repeat_five_shared import solve, apply
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_percentile_projection import project

METHODS = ('attention_none','attention_peers','attention_own','attention_flat',
           'attention_shuffled','attention_uniform','attention_masked','attention_direct',
           'attention')


def memory(keys, values):
    """Compress rows before pooling, so that each other person contributes equally."""
    if len(keys)<2:
        raise ValueError('At least two participants are required for peer retrieval')
    own = keys@values
    return own,(own.sum(0,keepdim=True)-own)/(len(own)-1)


def gather(select, own, peers):
    return select@own,select@peers


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys = nn.Linear(96,64,bias=False)
        self.values = nn.Sequential(nn.Linear(120,64),nn.GELU(),nn.Linear(64,48))
        self.queries = nn.Linear(96,64)
        self.decoder = nn.Sequential(nn.Linear(204,96),nn.GELU(),nn.Linear(96,6))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def reference(self, h, paired, residual):
        mid,tie = ranks(paired)
        features = torch.cat((h,2*mid-1,tie,paired.log1p()/4,4*residual),dim=-1)
        keys = self.keys(h).reshape(*h.shape[:2],4,16).permute(0,2,3,1).softmax(-1)
        values = self.values(features).reshape(*h.shape[:2],4,12).transpose(1,2)
        return keys,values

    def select(self, h):
        return self.queries(h).reshape(*h.shape[:2],4,16).transpose(1,2).softmax(-1)

    def decode(self, h, prior, start, retrieved=None):
        if retrieved is None:
            extra = torch.zeros_like(h)
        else:
            extra = torch.cat([v.transpose(1,2).flatten(2) for v in retrieved],2)
        features = torch.cat((h,4*(prior-.5),4*(start-.5),extra),dim=-1)
        return start+.25*center(self.decoder(features).tanh(),1)

    def forward(self, h, paired, residual, prior, start, enabled):
        n = paired.size(1)
        context = None
        if enabled:
            bank = memory(*self.reference(h[:,:n],paired,residual))
            context = gather(self.select(h[:,n:]),*bank)
        return self.decode(h[:,n:],prior,start,context)


@torch.inference_mode()
def estimate(model, panels, paired, net, control, permutation):
    """The measured rows are aligned. Keep each person's unequal query set intact."""
    source = Context(model).to(paired).eval()
    hidden = [source.encode(x[None]) for x in panels]
    blocks = [source.design(h,y[None]) for h,y in zip(hidden,paired,strict=True)]
    reference,errors,query,initial = zip(*blocks)
    maps = [torch.cat(items) for items in zip(*reference,strict=True)]
    residual = torch.cat(errors)
    common,individual = solve(*maps,residual)
    keys,values = net.reference(torch.cat([h[:,:128] for h in hidden]),paired,residual)
    # Shuffle all features and heads together, leaving the original ridge estimate intact.
    shuffled = values.transpose(1,2)[torch.arange(len(values))[:,None],permutation].transpose(1,2)
    full = memory(keys,values)
    flat = memory(torch.full_like(keys,1/keys.size(-1)),values)
    rotated = memory(keys,shuffled)
    predictions,effective = [],[]
    for i,(h,q,prior,w) in enumerate(zip(hidden,query,initial,individual,strict=True)):
        start = prior+apply(*q,common,w[None])
        args = h[:,128:],prior,start
        select = net.select(args[0])
        effective.append((select@keys[i]).square().sum(-1).reciprocal().mean(-1)[0])
        def retrieve(bank, weights=select):
            return gather(weights,bank[0][i],bank[1][i])
        own,peers = retrieve(full)
        blank = torch.zeros_like(own)
        variants = [start,net.decode(*args,(own,peers)),control.decode(*args),
                    net.decode(*args,(blank,peers)),net.decode(*args,(own,blank)),
                    net.decode(*args,retrieve(flat)),net.decode(*args,retrieve(rotated)),
                    net.decode(*args,retrieve(full,torch.full_like(select,1/16))),
                    net.decode(*args)]
        predictions.append(torch.cat(variants))
    return predictions,torch.stack(effective)


def train(model, x, y, site, mass, owners, seed, *, steps=4800, tail=1600, every=40, progress=None):
    if tail<every or tail>steps or every<1 or tail%every or steps%every:
        raise ValueError('Require complete averaging periods')
    choices = [np.flatnonzero(owners==i) for i in range(len(site))]
    torch.manual_seed(seed)
    net = Attention()
    branches = []
    for branch in net,deepcopy(net):
        opt = torch.optim.AdamW(branch.parameters(),lr=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
        branches.append((branch,opt,schedule,torch.optim.swa_utils.AveragedModel(branch)))
    source = Context(model).eval()
    torch.manual_seed(seed-400)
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
            reference,residual,query,prior = source.design(h,paired)
            start = prior+apply(*query,*solve(*reference,residual))
        losses = []
        for j,(branch,opt,schedule,average) in enumerate(branches):
            prediction = branch(h,paired,residual,prior,start,j==0)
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
    if predictions.shape!=(2,9,*parent.shape):
        raise ValueError('Require two seeds and nine forecasts including the original')
    merged = np.stack([project(p) for p in predictions.mean(0)])
    def update(p):
        return project(parent+(p-merged[0]))
    forecasts = [update(p) for p in merged[2:]]+[merged[1],update(merged[1])]
    return dict(zip(METHODS,forecasts,strict=True))
