"""Adapt historical seven-marker models with covariates from the whole visible specimen."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from scripts.repeat_antigen import training_panels
from scripts.repeat_population_learning import panel_weights, stratified, simulate
from scripts.repeat_sparse_distill import new_model, sparse
from scripts.repeat_sparse_learning import PREDICT, SEEN
from scripts.repeat_surface_network import GRID, grid_cdf


def midrank(values):
    """Empirical mid-distribution mapped to [-1,1], with equal ranks for tied counts."""
    rows = values.transpose(1,2).contiguous()
    ordered = rows.sort(-1).values
    left = torch.searchsorted(ordered,rows)
    right = torch.searchsorted(ordered,rows,right=True)
    return ((left+right)/rows.size(-1)-1).transpose(1,2)


def context(visible):
    """Use the same participant's seven observed log counts, including unlabeled cells."""
    shift = visible-visible.mean(1,keepdim=True)
    depth = shift.median(dim=-1,keepdim=True).values
    relative = shift-depth
    z = shift/visible.std(1,keepdim=True).clamp_min(.23)
    return torch.cat((z,relative,midrank(visible),midrank(relative),depth),dim=-1)


class PooledProjection(nn.Module):
    def __init__(self,project):
        super().__init__()
        self.original = project
        self.extra = nn.Linear(29,project.out_features,bias=False)
        nn.init.zeros_(self.extra.weight)

    def forward(self,cells):
        # The inherited projection starts with log1p(raw)/4 in the original order.
        # Indexing only SEEN excludes all reference targets and padded channels.
        measured = 4*cells[:,:,SEEN]
        return self.original(cells)+self.extra(context(measured))


def adapted(original):
    network = deepcopy(original)
    network.project = PooledProjection(network.project)
    return network


def train(panels,parent,mode,steps,batch):
    torch.manual_seed({'stable':54001,'spectrum':64007}[mode])
    keys,probabilities = panel_weights(panels)
    counts = torch.tensor(np.concatenate([panels[k] for k in keys]),dtype=torch.float32)
    sizes = torch.tensor([len(panels[k]) for k in keys])
    weights = torch.tensor(probabilities)
    membership = torch.repeat_interleave(torch.arange(len(sizes)),sizes)
    branches = {}
    for key,net in [('continued',deepcopy(parent)),('pooled',adapted(parent))]:
        net.train()
        groups = [dict(params=net.blocks.parameters()),dict(params=net.output.parameters())]
        if key=='pooled':
            groups.extend([dict(params=net.project.original.parameters()),
                           dict(params=net.project.extra.parameters(),lr=.00065)])
        else:
            groups.append(dict(params=net.project.parameters()))
        optimizer = torch.optim.AdamW(groups,lr=.00009)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.000007)
        branches[key] = net,optimizer,schedule,torch.optim.swa_utils.AveragedModel(net)
    width = torch.tensor(np.diff(np.log1p(GRID)),dtype=torch.float32)
    print(mode,len(keys),len(counts),steps,batch,flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step%64==0:
            counts = counts[(membership.float()+.95*torch.rand(len(counts))).argsort()]
        sample = simulate(stratified(counts,sizes,weights,batch),mode)
        ref = sample[:,:128,SEEN+PREDICT]
        query = sample[:,128:,SEEN]
        y = grid_cdf(sample[:,128:,PREDICT])
        losses = []
        for net,optimizer,schedule,average in branches.values():
            optimizer.zero_grad(set_to_none=True)
            estimate = sparse(net,ref,query)
            loss = ((estimate-y).square()*width).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step>=steps*3//4 and ((step+1)%100==0 or step+1==steps):
                average.update_parameters(net)
            losses.append(round(float(loss.detach()),6))
        if (step+1)%200==0 or step in (0,19,steps-1):
            print(step+1,losses,round(time.monotonic()-start,1),flush=True)
    return {key:branch[-1].module.state_dict() for key,branch in branches.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('mode',choices=('stable','spectrum'))
    cli.add_argument('--threads',type=int,default=2)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    source = args.folder/(args.mode+'_student.pt')
    destination = args.folder/(args.mode+'_pooled.pt')
    if destination.exists():
        raise FileExistsError(destination)
    if source.with_suffix('.sha256').read_text().split()!=[sha256(source.read_bytes()).hexdigest(),source.name]:
        raise ValueError('Different parent checkpoint')
    model = new_model()
    model.load_state_dict(torch.load(source,weights_only=True,map_location='cpu')['observed'])
    panels = training_panels(args.folder/'training',7)
    if len(panels)!=236 or sum(map(len,panels.values()))!=1151345:
        raise ValueError('Unexpected training bank')
    state = train(panels,model,args.mode,3600,4)
    with destination.open('xb') as f:
        torch.save(state,f)
    checksum = sha256(destination.read_bytes()).hexdigest()+'  '+destination.name
    destination.with_suffix('.sha256').write_text(checksum+'\n')
    print(checksum,flush=True)
