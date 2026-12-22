"""Learn a shared antibody-specific calibration rule on historical cells only."""
from pathlib import Path
import argparse
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_population_learning import panel_weights, simulate, stratified
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_depth import historical_panels
from scripts.repeat_surface_network import GRID, ReferenceBlock, grid_cdf


class MarkerEstimator(nn.Module):
    """Refine the joint model using a separate sequence of reference values for each tag."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.cell = nn.Sequential(nn.LayerNorm(192),nn.Linear(192,64))
        self.marker = nn.Linear(6,64)
        self.identity = nn.Parameter(torch.randn(1,7,1,64)*.1)
        self.blocks = nn.ModuleList(ReferenceBlock(64) for _ in range(2))
        self.normalize = nn.LayerNorm(64)
        self.adjust = nn.Linear(64,12,bias=False)
        nn.init.zeros_(self.adjust.weight)

    def forward(self, reference, query):
        if (reference.ndim!=3 or query.ndim!=3 or reference.shape[-1]!=27
                or query.shape[-1]!=20 or reference.shape[0]!=query.shape[0]):
            raise ValueError('Expected paired reference and visible-only query cells')
        batch,n,_ = reference.shape
        m = n+query.shape[1]
        logged = reference.log1p()
        center = logged.mean(1,keepdim=True)
        scale = logged.std(1,keepdim=True).clamp_min(.23)
        inputs = query.log1p()
        # Keep the encoder and mixture units identical to the earlier joint predictor.
        known = torch.cat((logged/4,(logged-center)/scale),dim=-1)
        visible = torch.cat((F.pad(inputs/4,(0,7)),
                             F.pad((inputs-center[:,:,:20])/scale[:,:,:20],(0,7))),dim=-1)
        features = torch.cat((F.pad(known,(0,1),value=1),F.pad(visible,(0,1))),dim=1)
        delta = torch.cat((logged[:,:,:20],inputs),dim=1)-center[:,:,:20]
        depth = delta.median(-1,keepdim=True).values
        cells = self.base.project(torch.cat((features,delta-depth),dim=-1))
        for layer in self.base.blocks:
            cells = layer(cells,n)
        prior = self.base.output(cells[:,n:]).reshape(batch,m-n,7,12)

        # The same attention weights are learned across markers. Keys and values
        # only come from labeled cells, including their tag-specific residuals.
        mean = center[:,:,20:]
        unit = scale[:,:,20:]
        def pad(x):
            return F.pad(x,(0,0,0,m-n))
        observed = logged[:,:,20:]
        info = torch.stack((pad(observed)/4,pad((observed-mean)/unit),
                            pad(observed-mean-depth[:,:n]),mean.expand(-1,m,-1)/4,
                            unit.expand(-1,m,-1),depth.expand(-1,-1,7)),dim=-1)
        tags = self.marker(info.transpose(1,2))+self.identity+self.cell(cells)[:,None]
        tags = tags.reshape(batch*7,m,64)
        for layer in self.blocks:
            tags = layer(tags,n)
        change = self.adjust(self.normalize(tags[:,n:]))
        logits = prior.float()+change.reshape(batch,7,m-n,12).transpose(1,2).float()
        weight,offset,raw_width = logits.chunk(3,dim=-1)
        location = mean[...,None]+offset*unit[...,None]
        width = .035+F.softplus(raw_width)*unit[...,None]
        mass = ((self.base.threshold-location[...,None])/width[...,None]).sigmoid()
        return (mass*weight.softmax(-1)[...,None]).sum(-2).clamp(0,1)


def training_panels(folder,sites):
    if sites not in (5,7):
        raise ValueError('Only historical folds are supported')
    panels = historical_panels(folder,'none')
    counts = dict(Oxford=108,Cambridge=42)
    if sites==7:
        counts.update(NIH=17,Xvir=24)
    for site,n in counts.items():
        with np.load(folder/f'{site}_full.npz') as bank:
            if len(bank.files)!=n or any(not k.startswith(site+'-') for k in bank.files):
                raise ValueError('Historical roster differs')
            panels.update({key:bank[key] for key in bank.files})
    return panels


def learn(folder,mode,sites,adapt,steps):
    torch.manual_seed({'stable':6235,'spectrum':7822}[mode])
    torch.set_float32_matmul_precision('high')
    panels = training_panels(folder,sites)
    names,weight = panel_weights(panels)
    counts = np.concatenate([panels[k] for k in names])
    print(mode,sites,adapt,len(names),len(counts),flush=True)
    table = torch.tensor(counts,device='cuda',dtype=torch.float32)
    sizes = torch.tensor([len(panels[k]) for k in names],device='cuda')
    weights = torch.tensor(weight,device='cuda')
    group = torch.repeat_interleave(torch.arange(len(sizes),device='cuda'),sizes)
    net = CaptureEstimator(head='mixture')
    path = folder/f'{mode}_{sites}.pt'
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    # Construct both branches before choosing one so paired runs start with matching RNG.
    expanded = MarkerEstimator(net)
    model = (expanded if adapt else net).cuda()
    parameters = [{'params':net.parameters()}]
    rates = [.000055]
    if adapt:
        extra = [p for name,p in model.named_parameters() if not name.startswith('base.')]
        parameters.append({'params':extra})
        rates.append(.00028)
    optimizer = torch.optim.AdamW(parameters,fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,rates,total_steps=steps,pct_start=.1)
    average = torch.optim.swa_utils.AveragedModel(model)
    width = torch.tensor(np.diff(np.log1p(GRID)),device='cuda',dtype=torch.float32)
    for step in range(steps):
        if step%64==0:
            table = table[(group.float()+.95*torch.rand(len(table),device='cuda')).argsort()]
        sample = simulate(stratified(table,sizes,weights,24),mode)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prediction = model(sample[:,:128],sample[:,128:,:20])
        truth = grid_cdf(sample[:,128:,20:])
        loss = ((prediction-truth).square()*width).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step>=steps*3//4 and (step+1)%100==0:
            average.update_parameters(model)
        if step%500==0:
            print(step,float(loss.detach()),flush=True)
    return average.module.state_dict()


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('folder',type=Path)
    args.add_argument('mode',choices=['stable','spectrum'])
    args.add_argument('sites',type=int,choices=(5,7))
    args.add_argument('variant',choices=['joint','marker'])
    args.add_argument('output',type=Path)
    config = args.parse_args()
    if config.output.exists():
        raise FileExistsError(config.output)
    state = learn(config.folder,config.mode,config.sites,config.variant=='marker',6000)
    torch.save(state,config.output)
    print(hashlib.sha256(config.output.read_bytes()).hexdigest(),config.output,flush=True)
