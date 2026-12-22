"""1001. Calibrate phase risk directly with per-cell attention over the current image."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit,logit
import torch
from torch import nn

from scripts import systems_division_analogues as parent
from scripts import systems_division_population as pop
from scripts import systems_division_renewal as b
from scripts.systems_division_memory import store_npz,transform
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-attention'
PLAN = 'efd28fbaf5abb202d39b1aadc8504afc7d06f856190828c75d44d126afe5b686'
PRIOR = 'c78badb7d986bff6d6c9f63182db49c84f1c8542f90e45c8665ab8d4393cbf8a'
SCORES = 'e92653fc04c173a4f890543c139035885fa0ddc2397a2faaab65cb715022f1fb'
SEEDS = (1001,2001,3001)
STEPS = 720
DESIGNS = ('alone','uniform','short','early','direct','joint')
MODES = (*DESIGNS[:-1],'first','second','third','rotate','half','joint')
NAMES = tuple('attention_'+k for k in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_attention_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    parent.freeze(old['lock'])
    return old


def attend(q,k,v,group,n):
    # Associativity avoids an N by N matrix. Subtract the focal cell explicitly.
    kv = k[:,:,None]*torch.cat((v,torch.ones_like(v[:,:1])),dim=1)[:,None,:]
    total = kv.new_zeros(n,*kv.shape[1:]).index_add_(0,group,kv)
    weighted = (q[:,:,None]*(total[group]-kv)).sum(1)
    return weighted[:,:-1]/weighted[:,-1:].clamp(min=1.e-6)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Linear(28,12)
        self.cell = nn.Linear(65,24)
        self.message = nn.Linear(24,24)
        self.head = nn.Linear(32,16)
        self.readout = nn.Linear(16,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self,sequence,static,offset,group,n,mode,rotation=None):
        if mode=='short':
            sequence = transform(sequence,'recent')
        windows = nn.functional.silu(self.block(sequence.reshape(-1,4,28))).flatten(1)
        hidden = nn.functional.silu(self.cell(torch.cat((windows,static,offset[:,None]/4),dim=1)))
        q,k,v = self.message(hidden).chunk(3,dim=1)
        v = nn.functional.silu(v)
        if mode=='alone':
            context = torch.zeros_like(v)
        elif mode=='uniform':
            context = pop.peers(v,group,n)
        else:
            context = attend(torch.exp(2*q.tanh()),torch.exp(2*k.tanh()),v,group,n)
        if rotation is not None:
            context = context[rotation]
        features = nn.functional.silu(self.head(torch.cat((hidden,context),dim=1)))
        r = self.readout(features).ravel()
        return r-4 if mode=='direct' else offset+2*torch.tanh(r/2)


def partition(f,h):
    assert set(np.unique(h))==set(range(24,72,2))
    frames = images(f,h)
    return tuple([ix for ix in frames if low<=h[ix[0]]<=high]
                 for low,high in ((24,46),(24,34),(48,70)))


def read(site,receipt):
    source = pop.read(site)
    keep = (source['hour']>=24)&(source['hour']%2==0)
    panel = {k:v[keep] for k,v in source.items()}
    packet = b.load(b.checked(parent.HOME/(site+'.npz'),receipt['sites'][site]['file']))
    h = panel['hour']
    for k in ('field','hour','key'):
        np.testing.assert_equal(panel[k][h>=48],packet[k])
    panel['birth'] = packet['birth']
    p = b.load(parent.phase.previous(site+'.npz'))['phase']
    assert len(p)==len(h) and np.isfinite(p).all() and np.all((0<=p)&(p<=1))
    panel['offset'] = logit(p.clip(1.e-5,1.-1.e-5)).astype(np.float32)
    assert np.all(panel['outcome'][h>=48]==-1) and np.all(panel['outcome'][h<48]>=0)
    return panel


def train(features,y,frames,test,draws,mode,seed):
    torch.manual_seed(seed)
    net = Model()
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    for step,ids in enumerate(draws):
        if step==4*STEPS//5:
            opt.param_groups[0]['lr'] = .0006
        ix,group,n = pop.batch([frames[i] for i in ids])
        odds = net(*(v[ix] for v in features),group,n,mode)
        loss = nn.functional.binary_cross_entropy_with_logits(odds,y[ix])+2*(odds.sigmoid()-y[ix]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    held,rotated = [],[]
    with torch.no_grad():
        for j in range(0,len(test),32):
            block = test[j:j+32]
            ix,group,n = pop.batch(block)
            args = [*(v[ix] for v in features),group,n,mode]
            held.append(net(*args).numpy())
            if mode=='joint':
                rotate = torch.arange(len(ix))-1
                starts = np.r_[0,np.cumsum(list(map(len,block)))]
                rotate[starts[:-1]] = torch.from_numpy(starts[1:]-1)
                rotated.append(net(*args,rotation=rotate).numpy())
    weights = {k:v.numpy() for k,v in net.state_dict().items()}
    return np.concatenate(held),np.concatenate(rotated) if rotated else None,weights


def issue(pin):
    receipt = freeze(pin)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panels = [read(site,receipt) for site in b.SITES]
    sizes = [len(v['hour']) for v in panels]
    starts = np.r_[0,np.cumsum(sizes)]
    def concat(key):
        return torch.from_numpy(np.concatenate([v.pop(key) for v in panels]))
    features = list(map(concat,('seq','static','offset')))
    outcome = concat('outcome')
    y = (outcome>=2).float()
    all_frames,early,test = [],[],[]
    for start,v in zip(starts[:-1],panels,strict=True):
        train_ix,short_ix,hold = partition(v['field'],v['hour'])
        all_frames.append([start+ix for ix in train_ix])
        early.append([start+ix for ix in short_ix])
        test.extend(start+ix for ix in hold)
    rows = np.concatenate(test)
    np.testing.assert_equal(np.sort(rows),np.flatnonzero(outcome.numpy()==-1))
    np.testing.assert_equal(np.sort(np.concatenate(sum(all_frames,[]))),np.flatnonzero(outcome.numpy()>=0))
    estimates = {k:[] for k in (*DESIGNS,'rotate','half')}
    files,sites = {},{}
    for seed in SEEDS:
        for mode in DESIGNS:
            start = time.monotonic()
            groups = early if mode=='early' else all_frames
            draws = pop.schedule(groups,seed,STEPS)
            logits,rotated,weights = train(features,y,sum(groups,[]),test,draws,mode,seed)
            name = f'{seed}_{mode}.npz'
            files[name] = store_npz(HOME/name,**weights,draws=draws,logits=logits,
                                    **({} if rotated is None else dict(rotated=rotated)))
            estimates[mode].append(expit(logits.astype(float)))
            if rotated is not None:
                estimates['rotate'].append(expit(rotated.astype(float)))
                estimates['half'].append(expit((logits.astype(float)+features[-1].numpy()[rows])/2))
            print(name,round(time.monotonic()-start,1),flush=True)
    scores = {k:np.mean(v,axis=0) for k,v in estimates.items()}
    for key,p in zip(('first','second','third'),estimates['joint'],strict=True):
        scores[key] = p
    values = np.column_stack([scores[k] for k in MODES])
    assert np.all((values>=0)&(values<=1))
    pred = np.full((len(y),len(MODES)),np.nan)
    pred[rows] = values
    for i,(site,v) in enumerate(zip(b.SITES,panels,strict=True)):
        query = v['hour']>=48
        forecasts = pred[starts[i]:starts[i+1]][query]
        packet = {k:v[k][query] for k in ('hour','field','key')}
        assert len(forecasts)==b.SITES[site][0] and np.isfinite(forecasts).all()
        stamp = store_npz(HOME/(site+'.npz'),**packet,birth=v['birth'],pred=forecasts,names=NAMES)
        sites[site] = dict(file=stamp,pilot=int((~query).sum()),queries=len(forecasts))
    freeze(pin)
    for name,pinfile in files.items():
        b.checked(HOME/name,pinfile)
    for site,entry in sites.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=1001,sites=sites,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN,
                files=files,steps=STEPS,seeds=SEEDS,designs=DESIGNS,torch=str(torch.__version__))
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
