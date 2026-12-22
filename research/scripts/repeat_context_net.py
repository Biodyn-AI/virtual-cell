"""Learn from the visible cell population as well as a donor's labeled reference."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.repeat_panel_learning import groups, thin
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_depth import historical_panels, remeasure
from scripts.repeat_surface_network import GRID, ReferenceBlock, grid_cdf


class VisibleContext(nn.Module):
    """Update each representation using only the 20 observed counts across this donor."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.visible = nn.Linear(60,128)
        self.context = nn.ModuleList(ReferenceBlock(128) for _ in range(2))
        self.residual = nn.Linear(128,192,bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, features):
        # The first twenty columns of the inherited encoder are log(1+x)/4
        # on both reference and query cells. Ignore all other columns in this branch.
        logged = features[:,:,:20]*4
        delta = logged - logged.mean(1,keepdim=True)
        relative = delta - delta.median(2,keepdim=True).values
        scale = relative.std(1,keepdim=True).clamp_min(.23)
        cells = self.visible(torch.cat((logged/4,delta,relative/scale),dim=2))
        for layer in self.context:
            cells = layer(cells,cells.shape[1])
        return self.original(features) + self.residual(cells)


def contextual(base):
    base.project = VisibleContext(base.project)
    return base


def episodes(table, sizes, weights, batch, length):
    """Disjoint calibration and held cells, drawn from one shuffled panel per episode."""
    if sizes.min() < length:
        raise ValueError('Panel too short for disjoint sampling')
    index = torch.multinomial(weights,batch,replacement=True)
    count = sizes[index,None]
    offset = (torch.rand(batch,1,device=table.device)*count).long()
    first = sizes.cumsum(0)-sizes
    return table[first[index,None]+(offset+torch.arange(length,device=table.device)) % count]


def shift(counts):
    """Mix intact, reduced-depth and varied-contrast settings within each batch."""
    probability = torch.rand(len(counts),1,1,device=counts.device)
    return torch.where(probability < .30, counts,
                       torch.where(probability < .65, thin(counts), remeasure(counts)))


def train(source, excluded, steps):
    torch.manual_seed(3175)
    torch.set_float32_matmul_precision('high')
    panels = historical_panels(source,'none')
    with np.load(source/'uk.npz') as uk:
        panels.update({key:uk[key] for key in uk.files})
    names, weights = groups(panels,excluded)
    selected = [panels[key] for key in names]
    print('Historical panels',len(names),sum(map(len,selected)),excluded,flush=True)
    sizes = torch.tensor([len(row) for row in selected],device='cuda')
    weights = torch.tensor(weights,device='cuda')
    table = torch.tensor(np.concatenate(selected),device='cuda',dtype=torch.float32)
    panel = torch.repeat_interleave(torch.arange(len(sizes),device='cuda'),sizes)
    model = CaptureEstimator(head='mixture')
    model.load_state_dict(torch.load(source/'prior.pt',weights_only=True,map_location='cpu'))
    net = contextual(model).cuda()
    new = list(net.project.visible.parameters())+list(net.project.context.parameters())+list(net.project.residual.parameters())
    parameters = set(new)
    old = [p for p in net.parameters() if p not in parameters]
    optimizer = torch.optim.AdamW([{'params':old},{'params':new}],fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=[.00009,.00035],total_steps=steps,pct_start=.08)
    widths = torch.tensor(np.diff(np.log1p(GRID)),device='cuda',dtype=torch.float32)
    for step in range(steps):
        if step % 32 == 0:
            table = table[torch.argsort(panel.float()+.95*torch.rand(len(panel),device='cuda'))]
        # Longer contexts on some draws approximate the 896-cell deployment packet.
        length = 768 if step % 4 == 0 else 384
        counts = shift(episodes(table,sizes,weights,8192//length,length))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw = net(counts[:,:128],counts[:,128:,:20])
        truth = grid_cdf(counts[:,128:,20:])
        loss = ((raw-truth).square()*widths).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 500 == 0:
            print(excluded,step,float(loss.detach()),flush=True)
    return net.state_dict()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('dest',type=Path)
    cli.add_argument('exclude',choices=['Oxford','Cambridge','none'])
    args = cli.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    path = args.dest/f'context_{args.exclude}.pt'
    if path.exists():
        raise FileExistsError(path)
    state = train(args.source,args.exclude,6000)
    torch.save(state,path)
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path,flush=True)
