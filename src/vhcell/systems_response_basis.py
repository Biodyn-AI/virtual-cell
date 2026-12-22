"""Study 776. Shared production intervals with a separate observation term per clock."""
import math
import numpy as np
import torch
from torch import nn

from vhcell import systems_cis_dynamics as cis
from vhcell.systems_decay_inference import design

SEEDS = (776,1776,2776)
MODES = ('net','no_atlas','summary','shuffled','no_regions','direct','uniform','separate')
EARLIER = ('boost','flat','unfiltered','coupled','zero','median')
MATCHED = ('profile_flat','profile_ridge','profile_boost')
NEW = tuple('basis_'+mode for mode in MODES) + MATCHED
BASE = NEW + EARLIER


def stacks():
    common = MATCHED + EARLIER
    variants = {('basis' if mode=='net' else 'stack_'+mode):('basis_'+mode,*common)
                for mode in MODES}
    variants['basis_conventional'] = MATCHED + ('boost','flat','zero','median')
    variants['basis_without_network'] = common
    return variants


NAMES = (*stacks(),*NEW)


def pulses(processing,half,minutes):
    """Integrate each fixed production interval up to each observation time."""
    if (processing.shape!=half.shape or processing.ndim!=1 or minutes.ndim!=1
            or not np.isfinite(processing+half).all() or min(processing.min(),half.min())<=0
            or not np.isfinite(minutes).all() or (minutes<0).any()):
        raise ValueError('Invalid rates or sampling clock')
    a,b = 1./processing,math.log(2.)/half
    steps = np.array([[cis.step(max(t-start,0.),a,b) for start in (0.,20.,80.,360.)]
                      for t in minutes]).transpose(2,0,1)
    weights = -np.diff(steps,axis=2,append=0.)
    if weights.min() < -1e-12 or weights.sum(2).max()>1.+1e-12:
        raise ArithmeticError('Unphysical integration weights')
    return np.maximum(weights,0.)


def profile(x):
    """Separate abundance, expression breadth and availability from relative expression."""
    if x.ndim!=2 or (x<0.).any() or np.isinf(x).any():
        raise ValueError('Invalid expression profile')
    seen = np.isfinite(x)
    n = np.maximum(1,seen.sum(1))
    v = np.log1p(x)
    mean = np.nansum(v,1)/n
    centered = v-mean[:,None]
    spread = np.sqrt(np.nansum(centered**2,1)/n)
    stats = np.column_stack((mean,spread,(x>0).sum(1)/n,seen.mean(1)))
    stats[~seen.any(1),:3] = np.nan
    return stats,centered


def context_features(relative,train):
    """Preserve partial profiles. A missing value differs from observed average expression."""
    return np.column_stack((cis.standard(relative,train),cis.standard(np.isfinite(relative),train)))


def permutation(stats,train):
    """Keep the two profiles together. Only shuffle within split and matched strata."""
    rng = np.random.default_rng(776)
    strata = np.column_stack((train,stats[:,3],stats[:,7],
                              np.floor(np.nan_to_num(stats[:,[0,4]],nan=-1.)*2)))
    _,groups = np.unique(strata,axis=0,return_inverse=True)
    order = np.arange(len(train))
    for label in np.unique(groups):
        ids = np.flatnonzero(groups==label)
        order[ids] = rng.permutation(ids)
    return order


def integrate(drive,weights,ids,shared):
    """One shared early drive plus separate deviations, or fully independent drives."""
    selected = drive[:,ids+1]
    if shared:
        selected = torch.where((ids<3)[None,:,None],drive[:,:1]+.5*selected,selected)
    log_ratio = 3.*torch.tanh(selected)
    relative = torch.expm1(math.log(2.)*log_ratio)
    return torch.log1p((weights*relative).sum(-1))/math.log(2.)


class Curves(nn.Module):
    def __init__(self,widths,clocks):
        super().__init__()
        self.encoders = nn.ModuleList(nn.Sequential(nn.Dropout(p),nn.Linear(d,32))
            for d,p in zip(widths,(.04,.12,.12,.1,.04),strict=True))
        self.mix = nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Dropout(.18),
                                 nn.Linear(64,48),nn.SiLU())
        self.production = nn.Linear(48,7*4)
        self.direct = nn.Linear(48,clocks)

    def forward(self,blocks,kernel,ids,scale,mode):
        main,promoter,sequence,profile,summary = [f(v) for f,v in zip(self.encoders,blocks,strict=True)]
        if mode=='no_regions':
            sequence = torch.zeros_like(sequence)
        if mode=='no_atlas':
            summary = torch.zeros_like(summary)
        if mode in ('no_atlas','summary'):
            profile = torch.zeros_like(profile)
        context = main+.5*summary+.4*sequence
        activity = promoter+profile
        hidden = self.mix(torch.cat((context,activity,context*torch.tanh(activity)),dim=1))
        direct = scale*self.direct(hidden)
        if mode=='direct':
            return direct
        drive = self.production(hidden).reshape(-1,7,4)
        return direct+integrate(drive,kernel,ids,mode!='separate')


def estimate(mode,blocks,kernel,studies,y,train,seeds,epochs):
    target = y[train]
    median = np.nanmedian(target,0)
    scale = np.maximum(.025,np.nanmedian(abs(target-median),0))
    scale_t = torch.tensor(scale,dtype=torch.float32)
    present = np.isfinite(target)
    weight = torch.tensor(present*len(target)/present.sum(0),dtype=torch.float32)
    residual = torch.tensor(np.nan_to_num(target-median),dtype=torch.float32)
    raw = [torch.as_tensor(z,dtype=torch.float32) for z in blocks]
    kernel = torch.as_tensor(kernel,dtype=torch.float32)
    ids = torch.as_tensor(studies,dtype=torch.long)
    fit = torch.as_tensor(np.flatnonzero(train))
    hold = torch.as_tensor(np.flatnonzero(~train))
    estimates = []
    for seed in seeds:
        torch.manual_seed(seed)
        network = Curves([x.shape[1] for x in blocks],y.shape[1])
        opt = torch.optim.AdamW(network.parameters(),lr=.003,weight_decay=.04)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0003)
        def predict(idx):
            return network([x[idx] for x in raw],kernel[idx],ids,scale_t,mode)
        for _ in range(epochs):
            network.train()
            for batch in torch.randperm(len(fit)).split(512):
                error = (predict(fit[batch])-residual[batch])/scale_t
                loss = (torch.sqrt(error.square()+.08**2)*weight[batch]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(),2.)
                opt.step()
            scheduler.step()
        network.eval()
        with torch.no_grad():
            estimates.append(predict(hold).numpy()+median)
    return np.mean(estimates,0)


def fit(inputs,attrs,profiles,y,train,seeds=SEEDS,epochs=15,trees=100,guard=lambda:None):
    if (train.dtype!=bool or train.shape!=(len(y),) or train.all() or y.shape!=(len(train),17)
            or not np.isnan(y[~train]).all() or np.isinf(y).any()
            or np.any(np.isfinite(y[train]).sum(0)<2)):
        raise ValueError('Leaking held genes or missing clock')
    order = {name:i for i,name in enumerate(dict.fromkeys(inputs.series))}
    studies = np.array([order[v] for v in inputs.series])
    if len(order)!=6 or len(studies)!=17:
        raise ValueError('Expected six series and 17 clocks')
    main = cis.standard(inputs.general,train)
    promoters = cis.standard(inputs.unfiltered,train)
    packed = design(*attrs,train).matrix
    # The second half repeats availability flags, already represented in main.
    sequence = packed[:,16:packed.shape[1]//2].copy()
    del packed
    stats,relative = [np.column_stack(parts) for parts in zip(*map(profile,profiles),strict=True)]
    profiles_z = context_features(relative,train)
    summary = cis.standard(stats,train)
    shuffled = permutation(stats,train)
    kernel = pulses(inputs.processing,inputs.half,inputs.minutes)
    uniform = pulses(np.full(len(y),10.),np.full(len(y),240.),inputs.minutes)
    predictions = {}
    blocks = (main,promoters,sequence,profiles_z,summary)
    for mode in MODES:
        guard()
        views = (*blocks[:3],profiles_z[shuffled],summary) if mode=='shuffled' else blocks
        predictions['basis_'+mode] = estimate(mode,views,uniform if mode=='uniform' else kernel,
                                               studies,y,train,seeds,epochs)
    guard()
    x = np.column_stack(blocks)
    predictions['profile_flat'] = cis.network('flat',x,np.empty((len(x),0)),kernel,train,y,seeds,epochs)
    predictions['profile_ridge'],predictions['profile_boost'] = cis.conventional(x,y,train,trees,guard)
    if any(not np.isfinite(v).all() for v in predictions.values()):
        raise ArithmeticError('Nonfinite forecast')
    return predictions


def combine(base,cross,y):
    """Weights come exclusively from inner predictions for the training genes."""
    weights,estimates,diagnostics = {},{},{}
    for name,members in stacks().items():
        diagnostics[name] = {}
        w = cis.calibrate(np.stack([cross[k] for k in members]),y,diagnostics[name])
        estimates[name] = sum(v*base[k] for v,k in zip(w,members,strict=True))
        weights[name] = w.tolist()
    estimates.update({k:base[k] for k in NEW})
    return estimates,weights,diagnostics
