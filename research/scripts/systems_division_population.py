"""994. Time-ordered cell histories with a learned leave-one-out image summary."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit
import torch
from torch import nn

from scripts import systems_division_renewal as b
from scripts import systems_division_prevalence as prior
from scripts import systems_division_memory as memory
from scripts import systems_division_memory_score as old
from scripts import systems_division_transitions as steps
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-population'
PLAN = '2d51f68081325aaf854cddb2aa998599654cbd94f7fa40fb36097ab4df0151d1'
PRIOR = 'c0682db6653522f20b6ba5ff7ff3151e27ad8f841afbd903c2745c599b288080'
DESIGNS = ('joint','alone','short')
MODES = ('alone','short','first','second','rotate','memory','anchor','single',
         'raw','raw_alone','raw_short','joint')
NAMES = tuple('population_'+k for k in MODES)
SEEDS = (1994,2994)
UPDATES = {24:1400,36:2100,48:2800}


def previous(rel):
    return b.checked(prior.HOME/rel,b.manifest(prior.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    b.require(__debug__,'Enable checks')
    b.checked(Path('docs/systems_division_population_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    prior.freeze(b.digest(previous('frozen.sha256')))


def groups(f,h,end):
    # A sampled frame must contain the complete eligible roster at that time.
    def divide(use):
        ix = np.flatnonzero(use)
        ix = ix[np.lexsort((h[ix],f[ix]))]
        boundary = (np.diff(h[ix])!=0)|(np.diff(f[ix])!=0)
        return np.split(ix,np.flatnonzero(boundary)+1)
    return divide(h+2<=end),divide((h>=end)&(h<(72 if end==48 else end+12))&(h%2==0))


def peers(x,frame,n):
    total = x.new_zeros(n,x.shape[1]).index_add_(0,frame,x)
    size = torch.bincount(frame,minlength=n)
    return (total[frame]-x)/(size-1).clamp(min=1)[frame,None]


class Population(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(nn.Linear(28,20),nn.SiLU())
        self.cell = nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.message = nn.Sequential(nn.Linear(32,16),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,6))

    def forward(self,sequence,static,frame,n,mode):
        if mode=='short':
            sequence = memory.transform(sequence,'recent')
        windows = self.block(sequence.reshape(-1,4,28)).flatten(1)
        cell = self.cell(torch.cat((windows,static),dim=1))
        context = (cell.new_zeros(len(cell),16) if mode=='alone'
                   else peers(self.message(cell),frame,n))
        return self.head(torch.cat((cell,context),dim=1))


def static_features(x,panel):
    out = np.zeros((len(x),16),dtype=np.float32)
    out[:,:13] = np.column_stack((np.log1p(x[:,1])-2,x[:,2:4],x[:,4]/24,x[:,5:7],
                                  np.log1p(x[:,7]),np.arcsinh(x[:,11:13])-1,
                                  2*x[:,13:15],x[:,15]-7,2*x[:,16]))
    out[:,13+panel] = 1.
    return np.clip(out,-4.,4.)


def read(site):
    pins = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    def fetch(name):
        rel = f'2026-12-14-division-live-history/{site}/{name}.npz'
        return b.load(b.checked(b.BASE/rel,pins[rel]))
    train,query = fetch('pilot'),fetch('query')
    assert set(train)=={'field','key','x','lag'} and set(query)=={'field','key','x'}
    x,f,key = [np.concatenate((train[k],query[k])) for k in ('x','field','key')]
    n = len(train['lag'])
    h = x[:,0]
    assert h[:n].min()==2 and h[:n].max()==46 and h[n:].min()==48 and h[n:].max()==70
    outcome = np.full(len(x),-1)
    outcome[:n] = memory.labels(train['lag'],2 if site=='Granada' else 4)
    name = 'history_'+site+'.npz'
    digest = b.manifest(steps.HISTORY/'SHA256SUMS',steps.SEQUENCE)[name]
    with np.load(b.checked(steps.HISTORY/name,digest)) as history:
        assert int(history['train_n'])==n
        for k,r in [('hour',h),('field',f),('key',key)]:
            np.testing.assert_equal(history[k],r)
        seq,mask = history['seq'],history['mask']
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    series = np.empty((len(x),16,7),dtype=np.float32)
    for start in range(0,len(x),8192):
        ix = slice(start,start+8192)
        series[ix] = memory.channels(seq[ix],mask[ix])
    static = static_features(x,list(b.SITES).index(site))
    assert np.isfinite(static).all() and np.isfinite(series).all()
    return dict(seq=series,static=static,outcome=outcome,field=f,hour=h,key=key)


def schedule(groups_by_site,seed,steps):
    rng = np.random.default_rng(seed)
    sizes = np.array(list(map(len,groups_by_site)))
    panel = rng.choice(len(sizes),size=(steps,14),p=np.sqrt(sizes)/np.sqrt(sizes).sum())
    return np.r_[0,sizes.cumsum()[:-1]][panel]+rng.integers(sizes[panel])


def batch(images):
    rows = torch.from_numpy(np.concatenate(images))
    frame = torch.from_numpy(np.repeat(np.arange(len(images)),list(map(len,images))))
    return rows,frame,len(images)


def fit(seed,mode,sequence,static,y,train,draws,held):
    torch.manual_seed(seed)
    net = Population()
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    for step,ids in enumerate(draws):
        if step==4*len(draws)//5:
            opt.param_groups[0]['lr'] = .0006
        ix,frame,n = batch([train[j] for j in ids])
        logits = net(sequence[ix],static[ix],frame,n,mode)
        if step==0:
            initial = logits.detach().numpy().copy()
        loss = nn.functional.cross_entropy(logits,y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    predicted = []
    with torch.no_grad():
        for j in range(0,len(held),48):
            ix,frame,n = batch(held[j:j+48])
            predicted.append(net(sequence[ix],static[ix],frame,n,mode).softmax(1).numpy())
    return np.vstack(predicted),dict(initial=initial,**{k:v.numpy() for k,v in net.state_dict().items()})

def train(panels,save_file):
    offsets = np.cumsum([0]+[len(v['hour']) for v in panels])
    def collect(key):
        return torch.from_numpy(np.concatenate([v.pop(key) for v in panels]))
    sequence,static,y = map(collect,('seq','static','outcome'))
    output = np.full((len(DESIGNS),len(SEEDS),len(y),6),np.nan,dtype=np.float32)
    for cutoff,steps in UPDATES.items():
        by_site,held = [],[]
        for panel,start in zip(panels,offsets[:-1],strict=True):
            fit_rows,query = groups(panel['field'],panel['hour'],cutoff)
            by_site.append([start+ix for ix in fit_rows])
            held.extend(start+ix for ix in query)
        images = sum(by_site,[])
        ix = np.concatenate(held)
        eligible = np.concatenate(images)
        assert not np.intersect1d(ix,eligible).size and (y[eligible]>=0).all()
        for j,seed in enumerate(SEEDS):
            draws = schedule(by_site,seed,steps)
            save_file(f'{cutoff}_{seed}.npz',draws=draws,held=ix,train=eligible)
            for i,mode in enumerate(DESIGNS):
                start = time.monotonic()
                prob,state = fit(seed,mode,sequence,static,y,images,draws,held)
                output[i,j,ix] = prob
                name = f'{cutoff}_{seed}_{mode}.npz'
                save_file(name,**state)
                print(name,len(ix),round(time.monotonic()-start,1),flush=True)
    for v,left,right in zip(panels,offsets[:-1],offsets[1:],strict=True):
        h = v['hour']
        use = (h>=24)&(h%2==0)
        z = output[:,:,left:right]
        assert np.isnan(z[:,:,~use]).all()
        prob = z[:,:,use]
        np.testing.assert_allclose(prob.sum(-1),1.,atol=5.e-7,rtol=0.)
        assert prob.min()>0 and prob.max()<=1
        yield prob,{k:value[use] for k,value in v.items()}


def integrate(site,prob,metadata):
    _,raw,f,h,y,anchor = old.parent.inputs(site)
    x,_,lag,_,key = b.inputs(site)
    lag = lag[x[:len(lag),0]>=24]
    n = len(y)
    np.testing.assert_equal(lag>0,y)
    np.testing.assert_equal(metadata['field'],f)
    np.testing.assert_equal(metadata['hour'],h)
    np.testing.assert_equal(metadata['key'][n:],key)
    file = site+'.npz'
    duel = b.load(prior.previous(file))
    recalled = b.load(prior.parent.parent.previous(file))
    for packet in [duel,recalled]:
        for k,r in [('field',f[n:]),('hour',h[n:]),('key',key)]:
            np.testing.assert_equal(packet[k],r)
    base = anchor['pred'][:,-1]
    row = duel['pred'][:,duel['names'].tolist().index('duel_rows')]
    older = recalled['pred'][:,recalled['names'].tolist().index('memory_binary')]
    def cues(z):
        return old.features(z)[:,:2]
    full,alone,short = map(cues,prob.mean(axis=1,dtype=float))
    rotate = full.copy()
    for ix in old.images(f[n:],h[n:]):
        rotate[n+ix] = full[n+np.roll(ix,1)]
    variants = dict(joint=full,alone=alone,short=short,rotate=rotate,
                    first=cues(prob[0,0].astype(float)),second=cues(prob[0,1].astype(float)))
    zero,info = steps.corrections(raw,lag,f,None)
    models = dict(base=info)
    def combine(a):
        return expit((steps.odds(a)+steps.odds(row))/2)
    scores = dict(memory=combine(older),anchor=combine(base))
    for k,extra in variants.items():
        updated,models[k] = steps.corrections(raw,lag,f,extra)
        single = expit(steps.odds(base)+steps.odds(steps.observed(updated))-steps.odds(steps.observed(zero)))
        scores[k] = combine(single)
        if k=='joint':
            scores['single'] = single
    for name,p in zip(('raw','raw_alone','raw_short'),prob,strict=True):
        scores[name] = p[:,n:,2:].mean(0,dtype=float).sum(1)
    assert models['joint']==models['rotate']
    pred = np.column_stack([scores[k] for k in MODES])
    assert len(pred)==b.SITES[site][0] and pred.min()>=0 and pred.max()<=1
    return dict(pred=pred,names=NAMES,field=f[n:],hour=h[n:],key=key,birth=anchor['birth']),dict(
        pilot=n,events=int(y.sum()),models=models,queries=len(pred))


def issue(pin):
    freeze(pin)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panels = [read(site) for site in b.SITES]
    stamps,files = {},{}
    def write(name,**values):
        stamps[name] = memory.store_npz(HOME/name,**values)
    for site,(prob,metadata) in zip(b.SITES,train(panels,write),strict=True):
        write(site+'_network.npz',prob=prob,**metadata)
        packet,info = integrate(site,prob,metadata)
        name = site+'.npz'
        write(name,**packet)
        files[site] = dict(file=stamps[name],**info)
        print(site,info['queries'],flush=True)
    freeze(pin)
    for name,pinfile in stamps.items():
        b.checked(HOME/name,pinfile)
    note = dict(study=994,sites=files,names=NAMES,files=stamps,lock=pin,prior=PRIOR,plan=PLAN,
                seeds=SEEDS,designs=DESIGNS,updates=UPDATES,torch=str(torch.__version__),numpy=np.__version__)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
