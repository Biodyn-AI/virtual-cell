"""Adapt historical panel networks on expanded donor samples under assay variation."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_panel_learning import thin
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_depth import historical_panels, remeasure
from scripts.repeat_surface_network import GRID, grid_cdf


def panel_weights(panels):
    """Equal probability per source and square-root sample-size weights within a source."""
    labels = sorted(panels)
    labs = {}
    for key in labels:
        site = 'NewYork' if key.partition('_')[0] in ('P1','P2','P3','P4','P5','P6') else key.split('-')[0]
        if site not in ('NewYork','Oxford','Cambridge','Novartis','FredHutch','NIH','Xvir'):
            raise ValueError('Unrecognized historical panel')
        sample = panels[key]
        if sample.ndim!=2 or len(sample)<256 or sample.shape[1]!=27 or sample.min()<0:
            raise ValueError('Incomplete training sample')
        labs.setdefault(site,{})[key] = np.sqrt(len(sample))
    weights = {}
    for group in labs.values():
        scale = len(labs)*sum(group.values())
        weights.update({key:v/scale for key,v in group.items()})
    return labels,[weights[k] for k in labels]


def stratified(table,sizes,weights,batch):
    """Stratify the sampled positions over a shuffled donor to avoid repeated cells."""
    panel = torch.multinomial(weights,batch,replacement=True)
    lengths = sizes[panel,None]
    starts = torch.arange(257,device=sizes.device)*lengths//256
    r = torch.rand(batch,256,device=sizes.device)
    index = starts[:,:-1]+(r*starts.diff()).long()
    order = torch.rand_like(r).argsort(1)
    return table[(sizes.cumsum(0)-sizes)[panel,None]+index.gather(1,order)]


def simulate(counts,mode):
    """Vary the strength of assay shifts without changing the order of the markers."""
    b,n,d = counts.shape
    if mode=='stable':
        variant = thin(counts,background=False)
        # Some specimens have elevated ambient counts or marker-specific background.
        background = torch.rand(b,1,d,device=counts.device)**3
        variant += torch.poisson(background.expand_as(counts)*3.)
        keep = torch.rand(b,1,1,device=counts.device)
        return torch.where(keep<.47,counts,torch.where(keep<.78,variant,remeasure(counts)))
    if mode!='spectrum':
        raise ValueError('Unknown augmentation')
    # Split the lower count floor from expression above it and thin them separately.
    # Shared yield and marker-specific efficiency vary across the simulated specimen.
    def noise(rows,columns):
        return torch.randn(b,rows,columns,device=counts.device)

    floor = counts.kthvalue(60,dim=1,keepdim=True).values
    ambient = torch.minimum(counts,floor)
    excess = counts-ambient
    common = .8*noise(1,1) + .21*noise(n,1)
    def capture(values,shift):
        rate = shift.clamp(-2.2,1.8).exp()
        return torch.binomial(values,rate.clamp_max(1)) + torch.poisson(values*(rate-1).clamp_min(0))
    observed = capture(ambient,common+.65*noise(1,d)) + capture(excess,common+.6*noise(1,d))
    observed += torch.poisson((.55*noise(n,1)+noise(1,d)-.6).clamp(-4.,3.).exp())
    return torch.where(torch.rand(b,1,1,device=counts.device)<.22,counts,observed)


def estimate(net,reference,query):
    """Shrink the learned CDF slightly towards a mean over four 96-cell reference subsets."""
    overall = net(reference,query)
    indices = torch.arange(reference.shape[1],device=reference.device)
    parts = [net(reference[:,indices%4!=j],query) for j in range(4)]
    return (2*overall+torch.stack(parts).mean(0))/3


def train(folder,mode,include_new,steps):
    torch.manual_seed({'stable':8251,'spectrum':12081}[mode])
    torch.set_float32_matmul_precision('high')
    panels = historical_panels(folder,'none')
    counts = dict(Oxford=108,Cambridge=42)
    if include_new:
        counts.update(NIH=17,Xvir=24)
    for site,n in counts.items():
        with np.load(folder/f'{site}_full.npz') as bank:
            if len(bank.files)!=n or any(not k.startswith(site+'-') for k in bank.files):
                raise ValueError('Historical roster differs')
            panels.update({key:bank[key] for key in bank.files})
    names,weights = panel_weights(panels)
    print(mode,include_new,len(names),sum(len(panels[k]) for k in names),flush=True)
    table = torch.tensor(np.concatenate([panels[k] for k in names]),device='cuda',dtype=torch.float32)
    sizes = torch.tensor([len(panels[k]) for k in names],device='cuda')
    weights = torch.tensor(weights,device='cuda')
    membership = torch.repeat_interleave(torch.arange(len(sizes),device='cuda'),sizes)
    model = CaptureEstimator(head='mixture')
    model.load_state_dict(torch.load(folder/'prior.pt',weights_only=True,map_location='cpu'))
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(),fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.000095,total_steps=steps,pct_start=.08)
    widths = torch.tensor(np.diff(np.log1p(GRID)),device='cuda',dtype=torch.float32)
    # Average the late, low-learning-rate checkpoints in parameter space.
    average = torch.optim.swa_utils.AveragedModel(model)
    for step in range(steps):
        if step%64==0:
            table = table[torch.argsort(membership.float()+.95*torch.rand(len(table),device='cuda'))]
        sample = simulate(stratified(table,sizes,weights,32),mode)
        count = 96 if step%5==0 else 128
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            cdf = model(sample[:,:count],sample[:,128:,:20])
        truth = grid_cdf(sample[:,128:,20:])
        loss = ((cdf-truth).square()*widths).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step>=steps*3//4 and (step+1)%100==0:
            average.update_parameters(model)
        if step%500==0:
            print(mode,step,float(loss.detach()),flush=True)
    return average.module.state_dict()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('mode',choices=['stable','spectrum'])
    cli.add_argument('--seven',action='store_true')
    args = cli.parse_args()
    sites = 7 if args.seven else 5
    output = args.folder/f'{args.mode}_{sites}.pt'
    if output.exists():
        raise FileExistsError(output)
    state = train(args.folder,args.mode,args.seven,4800)
    torch.save(state,output)
    print(hashlib.sha256(output.read_bytes()).hexdigest(),output,flush=True)
