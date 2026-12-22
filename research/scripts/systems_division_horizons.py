"""1035. Learn near-term division risk with auxiliary forecasts of subsequent events."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,logit
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits
from scripts import systems_division_growthclock as parent
from scripts import systems_division_renewal as b
from scripts.systems_division_population import static_features
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-20-systems-division-horizons'
PLAN = 'c213857fb9f334cb7a6221943920bbac4439b9a7a1aa3cff11494da4d57b5832'
PRIOR = 'ad1ab16a0415833dca2a6e4789000e69e06c5f862fecbb7dc1456701aa38feb6'
SCORES = 'a68f5edc368395b83aa2e97182dea6ba2cb271f598049dd215ab8ad5580b3364'
FITS = ('first','shuffled','no_loss','no_growth','two','joint')
MODES = (*FITS[:-1],'seed1','seed2','seed3','full','rotate','joint')
NAMES = tuple('horizons_'+k for k in MODES)
SEEDS = (1035,2035,3035)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_horizons_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    assert old['prior']==parent.PRIOR
    return old


def successors(obs,edges,rate,keys):
    """Connect only the same unbranched cell, never across a split or a merge."""
    frame = {o[1]:o[0] for o in obs}
    pairs = {(a,b) if frame[a]<frame[b] else (b,a) for a,b in edges
             if a in frame and b in frame and abs(frame[a]-frame[b])==1}
    outgoing = Counter(a for a,b in pairs)
    incoming = Counter(b for a,b in pairs)
    follow = {a:b for a,b in pairs if outgoing[a]==incoming[b]==1}
    index = {k:i for i,k in enumerate(keys)}
    assert len(index)==len(keys) and set(index)<=frame.keys()
    after = np.full(len(keys),-1)
    for k,i in index.items():
        for _ in range(2*rate):
            k = follow.get(k)
            if k is None:
                break
        after[i] = index.get(k,-1)
    return after


def targets(status,link):
    """Store conditional outcomes. Negative one is an unobserved training label."""
    y = np.full((len(status),4),-1,dtype=np.int64)
    cursor = np.arange(len(y))
    for j in range(4):
        rows = np.flatnonzero(cursor>=0)
        y[rows,j] = status[cursor[rows]]
        cursor[rows] = np.where(y[rows,j]==0,link[cursor[rows]],-1)
    return y


def rotate_future(y,groups):
    alternate = y.copy()
    for ix in groups:
        rows = ix[y[ix,0]==0]
        alternate[rows,1:] = y[np.roll(rows,1),1:]
    return alternate


def labels(site,x,field):
    # All keys here are from decisions whose two-hour window ends by hour 48.
    source = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    paths = {Path(path).name:b.checked(b.BASE/path,sha) for path,sha in source.items()}
    pilot = b.load(paths['pilot.npz'])
    use = np.isin(pilot['x'][:,0],np.arange(24,48,2))
    np.testing.assert_equal(pilot['x'][use],x)
    np.testing.assert_equal(pilot['field'][use],field)
    lag = pilot['lag'][use]
    status = np.where(lag>0,1,np.where(lag<0,2,0))
    rate = 2 if site=='Granada' else 4
    reader = parent.geometry
    groups = reader.granada(paths['transient.json']) if rate==2 else (
        (k,*reader.clemson(paths[f'mdamb_FLD_{k}.xml'])) for k in np.unique(field))
    after = np.full(len(x),-2)
    for group,obs,edges in groups:
        rows = np.flatnonzero(field==group)
        assert np.all(after[rows]==-2)
        nxt = successors([o for o in obs if o[0]<=46*rate],edges,rate,pilot['key'][use][rows])
        after[rows] = np.where(nxt>=0,rows[nxt],-1)
    assert np.all(after>=-1)
    live = after>=0
    np.testing.assert_equal(x[after[live],0],x[live,0]+2)
    np.testing.assert_equal(x[after[live],1],x[live,1]+2)
    return targets(status,after),after


def inputs(x,p,raw,count,site):
    observed = np.arange(1,9)<count[:,None]
    dx = np.clip((raw[:,:8]-raw[:,1:9])/.15,-4,4)
    recent = np.dstack((dx*observed[:,:,None],observed)).reshape(len(x),24)
    slow = parent.posterior(raw,count,2)[:,1:].reshape(len(x),4)
    shared = static_features(x,site)
    return np.c_[recent,shared,slow,logit(p.clip(1.e-5,.99999))/4].astype(np.float32)


def read(site,old):
    receipt = parent.freeze(old['lock'])
    x,f,p,y,anchor,ids = parent.parent.inputs(site,parent.parent.freeze(receipt['lock']))
    n = len(y)
    source = old['sites'][site]
    archive = b.load(b.checked(parent.HOME/(site+'_measurements.npz'),source['measurements']))
    raw,count = archive['raw'],archive['count']
    assert np.all(count>=5) and n==source['pilot']
    matrix = np.vstack([inputs(x[i:i+4096],p[i:i+4096],raw[i:i+4096],count[i:i+4096],
                               list(b.SITES).index(site)) for i in range(0,len(x),4096)])
    del raw,archive
    label,link = labels(site,x[:n],f[:n])
    np.testing.assert_allclose(label[:,0]==1,y+p[:n],atol=1.e-14)
    assert np.all((x[:n,0,None]+np.arange(2,9,2)<=48)|(label<0))
    alt = rotate_future(label,images(f[:n],x[:n,0]))
    assert np.isfinite(matrix).all() and matrix.shape==(len(x),45)
    return matrix,label,alt,link,anchor,ids


def loss(out,offset,y,mode):
    width = {'first':1,'two':2}.get(mode,4)
    split = torch.cat(((offset+2*torch.tanh(out[:,0]/2))[:,None],out[:,2::2]-4),dim=1)
    event = (y==1).to(out.dtype)
    values = binary_cross_entropy_with_logits(split,event,reduction='none')
    if mode!='no_loss':
        miss = binary_cross_entropy_with_logits(out[:,1::2]-3,(y==2).to(out.dtype),reduction='none')
        values = values+.5*miss*(1-event)
    ok = y>=0
    means = (values*ok).sum(0)/ok.sum(0).clamp(min=1)
    squared = (split[:,0].sigmoid()-event[:,0]).square().mean()
    return means[0]+2*squared+.25*means[1:width].sum()


def schedule(sizes,seed):
    # Common draws across refits make the effect of the auxiliary labels auditable.
    rng = np.random.default_rng(seed)
    q = np.sqrt(sizes)
    panels = rng.choice(len(sizes),size=(900,512),p=q/q.sum())
    draws = np.empty_like(panels)
    for i,size in enumerate(sizes):
        ix = panels==i
        draws[ix] = sum(sizes[:i])+rng.integers(size,size=ix.sum())
    return draws


def train(x,y,query,draws,mode,seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(45,40),nn.SiLU(),nn.Linear(40,24),nn.SiLU(),nn.Linear(24,8))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    if mode=='no_growth':
        x,query = x.clone(),query.clone()
        x[:,40:44] = 0.
        query[:,40:44] = 0.
    for step,ix in enumerate(draws):
        if step==720:
            opt.param_groups[0]['lr'] = .0006
        batch = x[ix]
        error = loss(net(batch),4*batch[:,44],y[ix],mode)
        if step==0:
            initial = float(error.detach())
        opt.zero_grad(set_to_none=True)
        error.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        raw = torch.cat([net(chunk)[:,0] for chunk in query.split(4096)])
    weights = {k:v.detach().numpy() for k,v in net.state_dict().items()}
    assert torch.isfinite(raw).all()
    return 2*np.tanh(raw.numpy().astype(float)/2),initial,weights


def forecasts(anchor,ids,shifts):
    offset = logit(anchor.clip(1.e-5,.99999))
    prob = {k:expit(offset+.5*v) for k,v in shifts.items()}
    est = {k:v.mean(0) for k,v in prob.items()}
    est.update(zip(MODES[5:8],prob['joint']))
    est['full'] = expit(offset+shifts['joint']).mean(0)
    delta = est['joint']-anchor
    rotate = delta.copy()
    for ix in images(ids['field'],ids['hour']):
        rotate[ix] = np.roll(delta[ix],1)
    est['rotate'] = np.clip(anchor+rotate,0,1)
    return np.column_stack([est[k] for k in MODES])


def issue(pin):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old = freeze(pin)
    files,panels = {},{}
    for site in b.SITES:
        matrix,y,alt,link,anchor,ids = read(site,old)
        n = len(y)
        stamp = store_npz(HOME/(site+'_measurements.npz'),matrix=matrix,target=y,link=link,alternate=alt)
        files[site] = dict(measurements=stamp,queries=len(anchor),pilot=n,
                           counts=[np.bincount(v[v>=0],minlength=3).tolist() for v in y.T])
        panels[site] = matrix[:n],y,alt,matrix[n:],anchor,ids
        print(site,files[site],flush=True)
    sizes = [len(z[1]) for z in panels.values()]
    x,truth,shuffled,query = [torch.from_numpy(np.vstack([v[j] for v in panels.values()])) for j in range(4)]
    weights,initial,shifts = {},{},{}
    for seed in SEEDS:
        draws = schedule(sizes,seed)
        weights['draws_'+str(seed)] = draws
        for mode in FITS:
            key = mode+'_'+str(seed)
            y = shuffled if mode=='shuffled' else truth
            delta,initial[key],fitted = train(x,y,query,draws,mode,seed)
            shifts.setdefault(mode,[]).append(delta)
            weights.update({key+'_'+k:v for k,v in fitted.items()})
            print(key,initial[key],flush=True)
    models = store_npz(HOME/'model.npz',**weights)
    start = 0
    for site,(_,_,_,_,anchor,ids) in panels.items():
        end = start+len(anchor)
        z = {k:np.stack(v)[:,start:end] for k,v in shifts.items()}
        pred = forecasts(anchor,ids,z)
        assert np.isfinite(pred).all() and pred.shape==(len(anchor),len(NAMES))
        files[site]['file'] = store_npz(HOME/(site+'.npz'),pred=pred,names=NAMES,**ids)
        start = end
    assert start==len(query)
    freeze(pin)
    note = dict(study=1035,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN,
                initial=initial,models=models)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])

