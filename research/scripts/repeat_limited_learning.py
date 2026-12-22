"""Learn distributions from sixteen paired cells, testing a specimen-level count anchor."""
import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_antigen import training_panels
from scripts.repeat_pooled_learning import adapted
from scripts.repeat_population_learning import panel_weights, stratified, simulate
from scripts.repeat_sparse_distill import new_model, padded
from scripts.repeat_sparse_learning import PREDICT, SEEN
from scripts.repeat_surface_network import GRID, grid_cdf


def anchor(ref,query):
    """Typical measured log concentration, independent of calibration target labels."""
    visible = torch.cat([ref[:,:,:7],query],1)
    return visible.log1p().mean(1).median(-1).values[:,None,None,None]


class Limited(nn.Module):
    def __init__(self,parent,*,anchored):
        super().__init__()
        self.base = adapted(parent)
        self.anchored = anchored
        if anchored:
            self.absolute = nn.Linear(192,6*12)
            self.gate = nn.Linear(192,6)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias,-2.)

    def mixture(self,raw,center,scale):
        values = raw.reshape(*raw.shape[:2],-1,12)
        logits,delta,width = values.float().chunk(3,dim=-1)
        location = center+scale*delta
        unit = .035+F.softplus(width)*scale
        mass = ((self.base.threshold-location[...,None])/unit[...,None]).sigmoid()
        return (mass*logits.softmax(-1)[...,None]).sum(-2).clamp(0,1)

    def forward(self,ref,query):
        if (ref.ndim!=3 or ref.shape[1:]!=(16,13) or query.ndim!=3 or
                query.shape[0]!=ref.shape[0] or query.shape[-1]!=7 or query.shape[1]==0):
            raise ValueError('Require exactly 16 paired cells and seven query channels')
        # Mirror the historical encoder up to the shared hidden representation.
        # Both branches get identical inputs and differ only in the output layers.
        full,masked = padded(ref,query)
        logged = full.log1p()
        center = logged.mean(1,keepdim=True)
        scale = logged.std(1,keepdim=True).clamp_min(.23)
        inputs = masked.log1p()
        known = torch.cat([logged/4,(logged-center)/scale],-1)
        missing = torch.cat([F.pad(inputs/4,(0,7)),F.pad((inputs-center[:,:,:20])/scale[:,:,:20],(0,7))],-1)
        features = torch.cat([F.pad(known,(0,1),value=1),F.pad(missing,(0,1))],1)
        # Thirteen zero placeholders force the legacy median to zero.
        deviation = torch.cat([logged[:,:,:20],inputs],1)-center[:,:,:20]
        cells = self.base.project(torch.cat([features,deviation],-1))
        for layer in self.base.blocks:
            cells = layer(cells,16)
        hidden = self.base.output[0](cells[:,16:])
        relative = self.mixture(self.base.output[1](hidden),center[:,:,20:,None],scale[:,:,20:,None])[:,:,:6]
        if not self.anchored:
            return relative
        absolute = self.mixture(self.absolute(hidden),anchor(ref,query),1.)
        return torch.lerp(relative,absolute,self.gate(hidden).sigmoid()[...,None]).clamp(0,1)


def train(panels,parent,mode,steps,batch):
    torch.manual_seed({'stable':74017,'spectrum':84029}[mode])
    keys,probabilities = panel_weights(panels)
    counts = torch.tensor(np.concatenate([panels[k] for k in keys]),dtype=torch.float32)
    sizes = torch.tensor([len(panels[k]) for k in keys])
    weights = torch.tensor(probabilities)
    membership = torch.repeat_interleave(torch.arange(len(sizes)),sizes)
    branches = {}
    for key in ('relative','anchored'):
        net = Limited(parent,anchored=key=='anchored').train()
        # The two original heads and identical input projections learn at matching rates.
        groups = [dict(params=net.base.blocks.parameters()),dict(params=net.base.output.parameters()),
                  dict(params=net.base.project.original.parameters()),
                  dict(params=net.base.project.extra.parameters(),lr=.00065)]
        if net.anchored:
            groups.extend([dict(params=net.absolute.parameters(),lr=.00065),
                           dict(params=net.gate.parameters(),lr=.00065)])
        optimizer = torch.optim.AdamW(groups,lr=.00014)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00001)
        branches[key] = net,optimizer,schedule,torch.optim.swa_utils.AveragedModel(net)
    width = torch.tensor(np.diff(np.log1p(GRID)),dtype=torch.float32)
    print(mode,len(keys),len(counts),steps,batch,flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step%64==0:
            counts = counts[(membership.float()+.95*torch.rand(len(counts))).argsort()]
        sample = simulate(stratified(counts,sizes,weights,batch),mode)
        ref = sample[:,:16,SEEN+PREDICT]
        q = sample[:,16:144,SEEN]
        y = grid_cdf(sample[:,16:144,PREDICT])
        losses = []
        for net,optimizer,schedule,average in branches.values():
            optimizer.zero_grad(set_to_none=True)
            estimate = net(ref,q)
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
    destination = args.folder/(args.mode+'_limited.pt')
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
