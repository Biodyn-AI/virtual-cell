"""Use paired marker relationships when estimating two-level reference corrections."""
import hashlib

import numpy as np
import torch
from torch import nn

from scripts.repeat_five_rank import center
from scripts.repeat_five_shared import solve, apply, simulate, episode
from scripts.repeat_percentile_learning import ranks


class Context(nn.Module):
    """Add a zero-initialized feature update to the earlier reference solver."""

    def __init__(self, network):
        super().__init__()
        self.network = network
        self.summary = nn.Sequential(nn.Linear(120, 128), nn.GELU(), nn.Linear(128, 64))
        self.norm = nn.LayerNorm(128)
        self.change = nn.Sequential(nn.Linear(352, 128), nn.GELU(), nn.Linear(128, 96))
        nn.init.zeros_(self.change[-1].weight)
        nn.init.zeros_(self.change[-1].bias)

    def encode(self, x):
        # Keep the older representation exact, including its transductive moments.
        base = self.network.base
        mid, tie = ranks(x)
        log = x.log1p()
        mean = log.mean(1, keepdim=True)
        sd = log.std(1, keepdim=True).clamp_min(.15)
        shifted = log-mean
        fraction = (x > 0).to(x.dtype).mean(1, keepdim=True)
        h = base.start(torch.cat((log/4, shifted, shifted/sd, center(shifted, 2), mid*2-1, tie,
                                  mean.expand_as(x)/4, sd.expand_as(x), fraction.expand_as(x)), 2))
        h = h+base.blocks[0](h)
        h = h+base.pool(torch.cat((h.mean(1, keepdim=True), h.std(1, keepdim=True)), 2))
        for block in base.blocks[1:]:
            h = h+block(h)
        h = base.norm(h)
        return h

    def summarize(self, h, measured):
        mid, tie = ranks(measured)
        log = measured.log1p()
        z = center(log, 1)/log.std(1, keepdim=True).clamp_min(.15)
        combined = torch.cat((h[:, :measured.size(1)], log/4, z, 2*mid-1, tie), dim=-1)
        pooled = self.summary(combined)
        return self.norm(torch.cat((pooled.mean(1), pooled.std(1, correction=0)), dim=-1))

    def modify(self, h, person, lab):
        context = torch.cat((person, lab.expand_as(person)), -1)
        inputs = torch.cat((h, context[:, None].expand(-1, h.size(1), -1)), -1)
        return h+self.change(inputs)

    def design(self, h, paired):
        base = self.network.base
        prior = base.end(h).sigmoid()
        n = paired.shape[1]
        initial = center(prior[:, n:], 1)+.5
        residual = ranks(paired)[0]-center(prior[:, :n], 1)-.5
        maps = [layer(h).tanh().reshape(*h.shape[:2], 6, 24).transpose(1, 2)
                for layer in (self.network.shared, base.map)]
        return ([center(z[:, :, :n], 2) for z in maps], residual,
                [center(z[:, :, n:], 2) for z in maps], initial)

    def forward(self, x, paired):
        h = self.encode(x)
        person = self.summarize(h, paired)
        adapted = self.modify(h, person, person.mean(0))
        reference, errors, query, initial = self.design(adapted, paired)
        return initial + apply(*query, *solve(*reference, errors)), initial

    def issue(self, panels, paired, *, mode='full', permutation=None):
        """One laboratory, allowing a different number of queries per person."""
        if mode not in ('full','local_mean','lab_local','no_shared','no_local','disabled'):
            raise ValueError('Unknown summary or solver ablation')
        hidden = [self.encode(x[None]) for x in panels]
        measured = paired
        if permutation is not None:
            measured = paired[torch.arange(len(paired))[:, None], permutation]
        h_ref = torch.cat([h[:, :paired.size(1)] for h in hidden])
        people = self.summarize(h_ref, measured)
        lab = people.mean(0, keepdim=True)
        parts = []
        for h,person,y in zip(hidden, people, paired, strict=True):
            if mode != 'disabled':
                local = lab if mode=='local_mean' else person[None]
                group = person[None] if mode=='lab_local' else lab
                h = self.modify(h, local, group)
            parts.append(self.design(h, y[None]))
        reference, errors, query, initial = zip(*parts)
        a,b = [torch.cat(items) for items in zip(*reference)]
        g, local = solve(a,b,torch.cat(errors),use_shared=mode!='no_shared',use_local=mode!='no_local')
        return [(v+apply(*q,g,w[None]))[0] for q,v,w in zip(query,initial,local,strict=True)]


def sample(site, mass, owners, choices=None):
    """Sample one block per specimen so large banks do not dominate an episode."""
    people = episode(site, mass).tolist()
    if choices is None:
        choices = [np.flatnonzero(owners == i) for i in range(len(site))]
    return torch.tensor([choices[i][torch.randint(len(choices[i]), ()).item()] for i in people])


def train(model, x, y, site, mass, owners, seed, *, steps=4800, average_every=40,
          trace=None, progress=None):
    if (len(owners)!=len(x) or len(mass)!=len(site) or len(y)!=len(x)
            or not np.array_equal(np.unique(owners), np.arange(len(site)))):
        raise ValueError('Expected every training specimen to own a block')
    choices = [np.flatnonzero(owners == i) for i in range(len(site))]
    torch.manual_seed(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00001)
    average = torch.optim.swa_utils.AveragedModel(model)
    visible, hidden = (torch.as_tensor(z, dtype=torch.float32) for z in (x,y))
    for step in range(steps):
        ids = sample(site,mass,owners,choices)[:,None]
        order = torch.rand(8, 256).argsort(1)
        observed, outcome = simulate(visible[ids, order], hidden[ids, order], step)
        if trace is not None:
            proof = hashlib.sha256()
            for item in (ids, order, observed, outcome):
                proof.update(item.contiguous().numpy().tobytes())
            trace.append(proof.hexdigest())
        target = ranks(outcome[:,128:])[0]
        estimate, prior = model(observed, outcome[:,:128])
        loss = (estimate-target).square().mean()+.25*(prior-target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step >= steps-steps//3 and (step+1) % average_every == 0:
            average.update_parameters(model)
        if progress is not None and (step+1) % 400 == 0:
            progress(step+1)
    return average.module.state_dict()
