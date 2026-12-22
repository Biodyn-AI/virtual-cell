"""Learn six conditional marker distributions, optionally supervising fourteen other proteins."""
import argparse
import copy
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_antigen import training_panels
from scripts.repeat_population_learning import panel_weights, stratified, simulate
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_surface_data import BACKBONE, TARGETS as ORIGINAL
from scripts.repeat_surface_network import GRID, ReferenceBlock, grid_cdf


ALL = BACKBONE+ORIGINAL
SEEN = [ALL.index(k) for k in INPUTS]
PREDICT = [ALL.index(k) for k in TARGETS]
EXTRA = [j for j in range(len(ALL)) if j not in SEEN+PREDICT]


def split(sample):
    """The extra marker labels reach the auxiliary loss only, never the input encoder."""
    calibration = sample[:,:128,SEEN+PREDICT]
    query = sample[:,128:,SEEN]
    y = sample[:,128:,PREDICT]
    labels = sample[:,:,EXTRA].log1p()
    paired = labels[:,:128]
    aux = (labels[:,128:]-paired.mean(1,keepdim=True))/paired.std(1,keepdim=True).clamp_min(.3)
    return calibration,query,y,aux


class Sparse(nn.Module):
    """A query cell attends to paired cells of the same participant."""

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(34,96)
        self.layers = nn.ModuleList(ReferenceBlock(96) for _ in range(3))
        self.norm = nn.LayerNorm(96)
        self.head = nn.Linear(96,6*12)
        self.auxiliary = nn.Linear(96,14)
        self.register_buffer('threshold',torch.tensor(np.log(1.5+GRID[:-1]),dtype=torch.float32),
                             persistent=False)

    def forward(self,ref,query,*,references=128):
        if (references not in (16,128) or ref.ndim!=3 or ref.shape[1:]!=(references,13) or query.ndim!=3
                or query.shape[0]!=ref.shape[0] or query.shape[-1]!=7):
            raise ValueError('Require the selected number of paired cells and seven visible markers')
        logged = ref.log1p()
        center = logged.mean(1,keepdim=True)
        scale = logged.std(1,keepdim=True).clamp_min(.23)
        measured = torch.cat((logged/4,(logged-center)/scale),dim=-1)
        visible = query.log1p()
        known = (visible-center[:,:,:7])/scale[:,:,:7]
        masked = torch.cat((F.pad(visible/4,(0,6)),F.pad(known,(0,6))),dim=-1)
        combined = torch.cat([F.pad(measured,(0,1),value=1),F.pad(masked,(0,1))],1)
        shift = torch.cat((logged[:,:,:7],visible),1)-center[:,:,:7]
        relative = shift-shift.median(-1,keepdim=True).values
        cells = self.project(torch.cat((combined,relative),-1))
        for layer in self.layers:
            cells = layer(cells,references)
        features = self.norm(cells[:,references:])
        raw = self.head(features).reshape(*query.shape[:2],6,12).float()
        logits,delta,width = raw.chunk(3,dim=-1)
        center_y,unit = center[:,:,7:,None],scale[:,:,7:,None]
        location = center_y+delta*unit
        width = .035+F.softplus(width)*unit
        probabilities = ((self.threshold-location[...,None])/width[...,None]).sigmoid()
        cdf = (probabilities*logits.softmax(-1)[...,None]).sum(-2).clamp(0,1)
        return cdf,self.auxiliary(features)


def fit(panels,mode,steps,batch,device):
    torch.manual_seed({'stable':30131,'spectrum':40141}[mode])
    keys,probabilities = panel_weights(panels)
    counts = np.concatenate([panels[k] for k in keys])
    table = torch.tensor(counts,device=device,dtype=torch.float32)
    sizes = torch.tensor([len(panels[k]) for k in keys],device=device)
    weights = torch.tensor(probabilities,device=device)
    membership = torch.repeat_interleave(torch.arange(len(sizes),device=device),sizes)
    model = Sparse().to(device)
    branches = {}
    for key in ('direct','auxiliary'):
        net = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(net.parameters(),lr=.0005)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.000025)
        branches[key] = net,optimizer,schedule,torch.optim.swa_utils.AveragedModel(net)
    widths = torch.tensor(np.diff(np.log1p(GRID)),device=device,dtype=torch.float32)
    print(mode,device,len(keys),len(table),steps,batch,flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step%64==0:
            table = table[(membership.float()+.95*torch.rand(len(table),device=device)).argsort()]
        ref,q,y,aux = split(simulate(stratified(table,sizes,weights,batch),mode))
        target = grid_cdf(y)
        losses = []
        for key,(net,optimizer,schedule,average) in branches.items():
            optimizer.zero_grad(set_to_none=True)
            cdf,other = net(ref,q)
            primary = ((cdf-target).square()*widths).sum(-1).mean()
            loss = primary+.05*F.mse_loss(other,aux) if key=='auxiliary' else primary
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step>=steps*3//4 and ((step+1)%100==0 or step+1==steps):
                average.update_parameters(net)
            losses.append(round(float(primary.detach()),6))
        if (step+1)%200==0 or step in (0,19,steps-1):
            print(step+1,losses,round(time.monotonic()-start,1),flush=True)
    return {k:v[-1].module.state_dict() for k,v in branches.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('mode',choices=('stable','spectrum'))
    cli.add_argument('output',type=Path)
    cli.add_argument('--threads',type=int,default=2)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(args.threads)
    panels = training_panels(args.folder,7)
    if len(panels)!=236 or sum(map(len,panels.values()))!=1151345:
        raise ValueError('Unexpected training bank')
    state = fit(panels,args.mode,4800,8,'cpu')
    with args.output.open('xb') as f:
        torch.save(state,f)
    print(sha256(args.output.read_bytes()).hexdigest(),args.output,flush=True)
