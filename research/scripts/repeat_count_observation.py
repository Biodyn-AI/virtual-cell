"""Compare direct CDF training with a fixed Poisson observation step on historical panels."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import gammaincc
import torch
from torch import nn

from scripts.repeat_antigen import MarkerEstimator, training_panels
from scripts.repeat_population_learning import panel_weights, simulate, stratified
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_network import GRID, grid_cdf


def kernel(rates):
    """Probability of at most k observed molecules given a nonnegative Poisson rate."""
    rates = np.asarray(rates,dtype=float)
    if rates.ndim!=1 or not np.isfinite(rates).all() or np.any(rates<0):
        raise ValueError('Invalid rates')
    return gammaincc(GRID[None,:-1]+1,rates[:,None])


class Observation(nn.Module):
    """Use the same learned distribution to represent latent intensities on a finer grid."""

    def __init__(self,model):
        super().__init__()
        self.model = model
        rates = torch.linspace(0,np.log1p(3072),193).expm1()
        model.base.threshold = ((rates[:-1]+rates[1:])/2).log1p()
        self.register_buffer('rates',rates,persistent=False)
        self.register_buffer('cdf',torch.tensor(kernel(rates.numpy()),dtype=torch.float32),
                             persistent=False)

    def observe(self,cumulative):
        # Summation by parts avoids subtracting two almost equal learned probabilities.
        with torch.autocast(device_type=cumulative.device.type,enabled=False):
            return ((cumulative.float() @ (self.cdf[:-1]-self.cdf[1:]))+self.cdf[-1]).clamp(0,1)

    def forward(self,reference,query):
        return self.observe(self.model(reference,query))


def predictor(observation):
    network = MarkerEstimator(CaptureEstimator('mixture'))
    return Observation(network) if observation else network


def train(folder,mode,steps):
    """Train both branches on exactly the same samples. Neither branch uses dropout."""
    torch.manual_seed({'stable':6247,'spectrum':7829}[mode])
    panels = training_panels(folder/'training',7)
    keys,probabilities = panel_weights(panels)
    counts = np.concatenate([panels[k] for k in keys])
    if len(keys)!=236 or counts.shape!=(1151345,27):
        raise ValueError('Changed historical input')
    print(mode,len(keys),len(counts),flush=True)
    table = torch.tensor(counts,device='cuda',dtype=torch.float32)
    sizes = torch.tensor([len(panels[k]) for k in keys],device='cuda')
    weights = torch.tensor(probabilities,device='cuda')
    group = torch.repeat_interleave(torch.arange(len(sizes),device='cuda'),sizes)
    current = torch.load(folder/f'{mode}_marker.pt',weights_only=True,map_location='cpu')
    branches = {}
    for key in ('direct','poisson'):
        model = predictor(key=='poisson')
        (model.model if key=='poisson' else model).load_state_dict(current)
        model.cuda()
        optimizer = torch.optim.AdamW(model.parameters(),fused=True)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,.00007,total_steps=steps,pct_start=.1)
        branches[key] = model,optimizer,schedule,torch.optim.swa_utils.AveragedModel(model)
    width = torch.tensor(np.diff(np.log1p(GRID)),device='cuda',dtype=torch.float32)
    for step in range(steps):
        if step%64==0:
            table = table[(group.float()+.95*torch.rand(len(table),device='cuda')).argsort()]
        sample = simulate(stratified(table,sizes,weights,24),mode)
        truth = grid_cdf(sample[:,128:,20:])
        for key,(model,optimizer,schedule,average) in branches.items():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                forecast = model(sample[:,:128],sample[:,128:,:20])
            loss = ((forecast-truth).square()*width).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step>=steps*3//4 and (step+1)%100==0:
                average.update_parameters(model)
            if step%400==0:
                print(step,key,float(loss.detach()),torch.cuda.max_memory_reserved(),flush=True)
    return {key:branch[-1].module.state_dict() for key,branch in branches.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('mode',choices=('stable','spectrum'))
    cli.add_argument('destination',type=Path)
    args = cli.parse_args()
    if args.destination.exists():
        raise FileExistsError(args.destination)
    state = train(args.folder,args.mode,3600)
    with args.destination.open('xb') as stream:
        torch.save(state,stream)
    print(sha256(args.destination.read_bytes()).hexdigest(),args.destination,flush=True)
