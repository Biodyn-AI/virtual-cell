"""Bridge latent RNA production and observed percentile changes across platforms."""
import math
import numpy as np
import torch
from torch import nn

from vhcell import systems_egf_programs as programs
from vhcell import systems_response_basis as basis
from vhcell import systems_cis_dynamics as cis

MODES = ('transport','midpoint','direct','no_history','no_line')
CONTROLS = ('flat','ridge','boost','kernel','mean','median','zero')
BASE = MODES+CONTROLS
STACKS = ('rank','linear','conventional','without_transport','statistical')
NAMES = STACKS+BASE


def positions(line,train):
    """External baseline abundance in one line, independent of both array arms."""
    observed = np.sort(line[train&np.isfinite(line)])
    if len(observed)<2:
        raise ValueError('Missing reference')
    q = (np.searchsorted(observed,line,'left')+np.searchsorted(observed,line,'right'))/(2*len(observed))
    return np.where(np.isfinite(line),q,.5).clip(.01,.99)


def move(p,delta):
    return torch.sigmoid(torch.logit(p)+delta)-p


def integrate(drive,kernel,ids):
    # The five early sequencing clocks and the arrays share a production term.
    own = drive[:,ids+1]
    early = ((ids==0)|(ids>=3))[None,:,None]
    signal = torch.where(early,drive[:,:1]+.65*own,own)
    change = torch.expm1(3.*math.log(2.)*torch.tanh(signal))
    return torch.log1p((kernel*change).sum(2))/math.log(2.)


class Percentiles(nn.Module):
    def __init__(self,widths,clocks):
        super().__init__()
        self.encode = nn.ModuleList(nn.Sequential(nn.Dropout(p),nn.Linear(d,32))
            for d,p in zip(widths,(.04,.15,.12,.12),strict=True))
        self.mix = nn.Sequential(nn.Linear(128,80),nn.SiLU(),nn.Dropout(.18),
                                 nn.Linear(80,48),nn.SiLU())
        self.drive = nn.Linear(48,4*int(clocks-4))
        self.readout = nn.Linear(48,clocks)
        self.slope = nn.Linear(48,clocks-8)

    def forward(self,x,kernel,ids,mad,position,mode):
        main,promoter,normal,line = (layer(v) for layer,v in zip(self.encode,x,strict=True))
        if mode=='no_line':
            line = torch.zeros_like(line)
        hidden = self.mix(torch.cat((main,promoter,normal,line),1))
        readout = self.readout(hidden)*mad
        if mode=='direct':
            return readout
        log2 = integrate(self.drive(hidden).view(len(main),-1,4),kernel,ids)
        p = position if mode not in ('midpoint','no_line') else torch.full_like(position,.5)
        # A given fold change produces a smaller rank change near the extremes.
        # The positive scale converts latent log changes to a shift on a logit axis.
        delta = log2[:,8:]*torch.sigmoid(self.slope(hidden))*.65
        return readout+torch.cat([log2[:,:8],move(p,delta)],1)


def estimate(mode,blocks,positions,kernel,inputs,y,train,seeds,epochs):
    y = y[train].copy()
    center = np.nanmedian(y,0)
    mad = np.maximum(1.e-5,np.nanmedian(abs(y-center),0))
    def tensor(z):
        return torch.as_tensor(z,dtype=torch.float32)
    fit = torch.as_tensor(np.flatnonzero(train))
    hold = torch.as_tensor(np.flatnonzero(~train))
    xs = [tensor(v) for v in blocks]
    kernel,ids = tensor(kernel),torch.as_tensor(inputs.series)
    ranks = tensor(positions[:,None])
    observed = np.isfinite(y)
    weights = observed/observed.mean(0)
    weights[:,:8] *= 0. if mode=='no_history' else .3
    scale,weight,target = map(tensor,(mad,weights,np.nan_to_num(y-center)))
    estimates = []
    for seed in seeds:
        torch.manual_seed(seed)
        network = Percentiles([v.shape[1] for v in blocks],len(center))
        opt = torch.optim.AdamW(network.parameters(),lr=.002,weight_decay=.06)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
        def apply(rows):
            return network([x[rows] for x in xs],kernel[rows],ids,scale,ranks[rows],mode)
        for _ in range(epochs):
            network.train()
            for batch in torch.randperm(len(fit)).split(512):
                residual = (apply(fit[batch])-target[batch])/scale
                loss = (torch.sqrt(residual.square()+.06**2)*weight[batch]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(),2.)
                opt.step()
            scheduler.step()
        network.eval()
        with torch.no_grad():
            estimates.append(apply(hold)[:,8:].numpy()+center[8:])
    return np.mean(estimates,0)


def fit(inputs,profiles,line,column,y,train,seeds=(860,1860,2860),epochs=14,trees=100,guard=lambda:None):
    if (train.dtype!=bool or train.shape!=(len(y),) or train.all() or y.ndim!=2
            or y.shape[1] not in (11,12) or not np.isnan(y[~train]).all() or np.isinf(y).any()
            or np.any(np.isfinite(y[train]).sum(0)<2) or (np.abs(y[:,8:])>1).any()
            or not np.array_equal(inputs.series,[0]*5+[1,1,2]+list(range(3,y.shape[1]-5)))):
        raise ValueError('Invalid split, units or clocks')
    p = positions(line[:,column],train)
    blocks = programs.views(inputs,profiles,line,train)
    kernel = basis.pulses(inputs.processing,inputs.half,inputs.minutes)
    base = []
    for mode in MODES:
        guard()
        base.append(estimate(mode,blocks,p,kernel,inputs,y,train,seeds,epochs))
    x = np.column_stack((*blocks,p,p*(1-p)))
    # Fit the unrestricted network on all clocks, rescaling the rank labels to
    # keep the log-response implementation's minimum scale from dominating.
    scaled = y.copy()
    scaled[:,8:] *= 10.
    flat = cis.network('flat',x,np.empty((len(x),0)),kernel,train,scaled,seeds,epochs)
    ridge,boost = cis.conventional(x,scaled[:,8:],train,trees,guard)
    z = cis.standard(programs.landmarks(blocks,train),train)
    similarity = np.empty_like(ridge)
    for k,target in enumerate(scaled[:,8:].T):
        ok = train&np.isfinite(target)
        u,v = z[ok],target[ok]
        center = np.median(v)
        cap = max(.01,5.*np.median(abs(v-center)))
        beta = np.linalg.solve(u.T@u+.1*len(v)*np.eye(u.shape[1]),u.T@(v-center).clip(-cap,cap))
        similarity[:,k] = center+z[~train]@beta
    base.extend([flat[:,8:]/10,ridge/10,boost/10,similarity/10])
    for statistic in (np.nanmean,np.nanmedian):
        base.append(np.broadcast_to(statistic(y[train,8:],0),ridge.shape))
    base.append(np.zeros_like(ridge))
    return np.stack(base).clip(-1.,1.)


def align(outer,fold,train,parts):
    """Match inner-only labels, never the outer experiment's percentile reference."""
    if np.any(fold[train]==outer) or (np.diff(train)<=0).any():
        raise ValueError('Unexpected training rows')
    missing = set(range(4))-{outer}
    forecasts = np.full((len(BASE),len(train)),np.nan)
    truth = np.full(len(train),np.nan)
    for group,both,p,ids,y in parts:
        expected = train[fold[train]==group]
        if (group not in missing or not np.array_equal(expected,ids) or not len(ids)
                or p.shape!=(len(BASE),len(both)) or y.shape!=ids.shape
                or not np.array_equal(both,np.flatnonzero(np.isin(fold,[outer,group])))):
            raise ValueError('Wrong inner labels')
        missing.remove(group)
        where = np.searchsorted(train,ids)
        forecasts[:,where] = p[:,np.searchsorted(both,ids)]
        truth[where] = y
    if missing or not np.isfinite(truth).all() or not np.isfinite(forecasts).all():
        raise ValueError('Incomplete inner predictions')
    return forecasts,truth


def combine(inner,outer,y):
    sets = (BASE,BASE,CONTROLS,BASE[1:],('direct',*CONTROLS))
    predictions,notes = [],{}
    for name,members in zip(STACKS,sets,strict=True):
        ids = [BASE.index(k) for k in members]
        p,info = programs.pool(inner[ids,:,None],outer[ids,:,None],y[:,None],name!='linear')
        predictions.append(p[:,0])
        notes[name] = dict(members=members,**info)
    return np.vstack((*predictions,outer)).clip(-1.,1.),notes
