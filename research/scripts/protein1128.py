"""1128. Learn query-specific reference weights across previously exposed assays."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts import protein1116 as base
from scripts.protein1107 import sha
from scripts.five_expected_rank_run import checked, read, write

net = base.old.net
SITES = {'Stanford', 'Berlin', 'Miami', 'Melbourne', 'CAVA', 'Immuno'}
STEPS = 2400


class Attention(nn.Module):
    """Learn a residual over 1076 using four distinct local reference neighborhoods."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.keys = nn.Linear(66, 64)
        self.context = nn.Sequential(nn.Linear(144, 96), nn.SiLU(), nn.Linear(96, 6))

    def forward(self, z, ref, hidden, lengths=None):
        n = ref.size(1)
        neural = self.backbone(z, ref, hidden, lengths)
        # Match query cells to the paired examples using only the visible features.
        keys = self.keys(z).reshape(*z.shape[:2], 4, 16).transpose(1, 2)
        q, k = keys[:, :, n:], keys[:, :, :n]
        # The query norm cancels inside the softmax.
        similarity = (q @ k.mT - .5 * k.square().sum(-1).unsqueeze(-2)) / 2
        ranks = net.ranks(ref) - .5
        observed = (ref > 0).float()
        values = torch.cat([ranks, observed], 2)
        weighted = (similarity.softmax(-1) @ values[:, None]).transpose(1, 2).flatten(2)
        spread = torch.cat([ranks.square().mean(1), observed.mean(1)], 1)
        design = torch.cat([z[:, n:], *neural, weighted, spread[:, None].expand(-1, q.size(2), -1)], 2)
        corrected = neural[0] + net.twin.center(self.context(design), lengths)
        return corrected, neural[0], neural[1]


def perturb(rng, cells):
    """Simulate shared capture depth, missing counts and variable background."""
    keep = rng.uniform(.25, 1., 11)
    retained = rng.binomial(cells.astype(np.int64), keep)
    background = rng.uniform(0., 2., 11) * rng.lognormal(-.125, .5, (*cells.shape[:2], 1))
    return (retained + rng.poisson(background)).astype(np.float32)


def sources():
    sites = base.old.bank.source.site_map()
    if set(sites) != SITES:
        raise ValueError('Unexpected training site')
    reader = base.old.bank.base.reader()
    groups = []
    for site, people in sites.items():
        ref, queries, _ = base.old.graph.old.previous.inputs(people)
        group = []
        for key, paired, visible in zip(people, ref, queries, strict=True):
            raw = reader(site, key)
            group.append(np.vstack([paired, np.column_stack([visible, raw])]).astype(np.float32))
        groups.append(group)
    if sum(map(len, groups)) != 140 or min(len(row) for group in groups for row in group) < 384:
        raise ValueError('Unexpected sample roster')
    return groups


def episodes(rng, groups, bank):
    # Train partly on one preparation, partly on multiple preparations per site.
    if rng.random() < .5:
        group = groups[rng.integers(len(groups))]
        selected = rng.choice(len(group), size=3, replace=False)
        cells = np.stack([group[i][rng.choice(len(group[i]), 384, replace=False)] for i in selected])
    else:
        cells = np.concatenate(net.twin.draw(rng, bank), 2)[:3, :384]
    if rng.random() < .45:
        cells = perturb(rng, cells)
    return torch.from_numpy(cells[:1] if rng.random() < .5 else cells)


def backbones():
    issued = read(checked(base.PRIOR / 'issued.json', base.HISTORY))
    return base.old.networks(base.PRIOR, read(checked(base.PRIOR / 'trained.json', issued['training'])))


def train(out):
    start = time.monotonic()
    groups = sources()
    bank = net.twin.load()
    back = backbones()
    outputs = {}
    for seed in net.SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng([1128, seed])
        model = Attention(back[seed, 'all']).train()
        opt = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=.00025),
                                 dict(params=model.keys.parameters()), dict(params=model.context.parameters())],
                                lr=.002, weight_decay=.025)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00003)
        trace = []
        for step in range(1, STEPS + 1):
            cells = episodes(rng, groups, bank)
            opt.zero_grad(set_to_none=True)
            z = net.features(cells[:, :, :5], net.VISIBLE)
            pred = model(z, cells[:, :128, 5:], net.HIDDEN)
            loss = net.loss(pred, net.ranks(cells[:, 128:, 5:]))
            loss.sum().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            trace.append(loss.detach().numpy())
            if step % 300 == 0:
                print(seed, step, round(time.monotonic() - start, 1), np.mean(trace[-300:], 0), flush=True)
        name = f'attention{seed}.npz'
        with (out / name).open('xb') as f:
            np.savez(f, trace=np.array(trace), **{k: v.numpy() for k, v in model.state_dict().items()})
        outputs[name] = sha(out / name)
    write(out / 'trained.json', dict(code=sha(Path(__file__)), previous=base.HISTORY, files=outputs,
                                      sites=sorted(SITES), bank=net.twin.sources.PIN, steps=STEPS))


if __name__ == '__main__':
    torch.set_num_threads(1)
    train(Path(sys.argv[1]))
