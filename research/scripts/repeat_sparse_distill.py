"""Adapt historical panel networks to seven measurements with and without a teacher."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from scripts.repeat_antigen import training_panels
from scripts.repeat_population_learning import panel_weights, stratified, simulate
from scripts.repeat_sparse_learning import PREDICT, SEEN
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_network import GRID, grid_cdf


def new_model():
    return CaptureEstimator(head='mixture')


def padded(ref,query):
    """Match the inherited channel order. Omitted markers always have the same filler."""
    large = ref.new_zeros((*ref.shape[:2],27))
    large[:,:,SEEN+PREDICT] = ref
    masked = query.new_zeros((*query.shape[:2],20))
    masked[:,:,SEEN] = query
    return large,masked


def sparse(model,ref,query):
    return model(*padded(ref,query))[:,:,:6]


@torch.no_grad()
def lesson(teacher,sample):
    values = padded(sample[:,:128,SEEN+PREDICT],sample[:,128:,SEEN])
    y = grid_cdf(sample[:,128:,PREDICT])
    # The teacher observes all historical inputs and the complete reference.
    # It never sees the six query outcomes.
    soft = teacher(sample[:,:128],sample[:,128:,:20])[:,:,:6]
    return values,y,soft


def adapt(panels,teacher,mode,steps,batch):
    torch.manual_seed({'stable':35137,'spectrum':45139}[mode])
    keys,probabilities = panel_weights(panels)
    counts = torch.tensor(np.concatenate([panels[k] for k in keys]),dtype=torch.float32)
    sizes = torch.tensor([len(panels[k]) for k in keys])
    weights = torch.tensor(probabilities)
    membership = torch.repeat_interleave(torch.arange(len(sizes)),sizes)
    students = {}
    for branch in ('observed','distilled'):
        model = deepcopy(teacher).train()
        optimizer = torch.optim.AdamW(model.parameters(),lr=.00011)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00001)
        students[branch] = model,optimizer,schedule,torch.optim.swa_utils.AveragedModel(model)
    width = torch.tensor(np.diff(np.log1p(GRID)),dtype=torch.float32)
    print(mode,len(keys),len(counts),steps,batch,flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step%64==0:
            counts = counts[(membership.float()+.95*torch.rand(len(counts))).argsort()]
        sample = simulate(stratified(counts,sizes,weights,batch),mode)
        inputs,y,soft = lesson(teacher,sample)
        losses = []
        for branch,(model,optimizer,schedule,average) in students.items():
            optimizer.zero_grad(set_to_none=True)
            estimate = model(*inputs)[:,:,:6]
            target = .65*y+.35*soft if branch=='distilled' else y
            loss = ((estimate-target).square()*width).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step>=steps*3//4 and ((step+1)%100==0 or step+1==steps):
                average.update_parameters(model)
            primary = ((estimate.detach()-y).square()*width).sum(-1).mean()
            losses.append(round(float(primary),6))
        if (step+1)%200==0 or step in (0,19,steps-1):
            print(step+1,losses,round(time.monotonic()-start,1),flush=True)
    return {k:v[-1].module.state_dict() for k,v in students.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('mode',choices=('stable','spectrum'))
    cli.add_argument('--threads',type=int,default=2)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    source = args.folder/(args.mode+'_joint.pt')
    dest = args.folder/(args.mode+'_student.pt')
    if dest.exists():
        raise FileExistsError(dest)
    if source.with_suffix('.sha256').read_text().split()!=[sha256(source.read_bytes()).hexdigest(),source.name]:
        raise ValueError('Different teacher checkpoint')
    teacher = new_model()
    teacher.load_state_dict(torch.load(source,weights_only=True,map_location='cpu'))
    panels = training_panels(args.folder/'training',7)
    if len(panels)!=236 or sum(map(len,panels.values()))!=1151345:
        raise ValueError('Unexpected training bank')
    state = adapt(panels,teacher.eval(),args.mode,3600,4)
    with dest.open('xb') as f:
        torch.save(state,f)
    checksum = sha256(dest.read_bytes()).hexdigest()+'  '+dest.name
    dest.with_suffix('.sha256').write_text(checksum+'\n')
    print(checksum,flush=True)
