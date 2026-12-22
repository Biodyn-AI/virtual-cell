"""1077. Shared human morphology encoder with auxiliary phase and consistency tasks."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit, logit, ndtri
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from scripts import division1068 as last
from scripts.division1068 import old
from scripts import systems_division_renewal as b

HOME = b.BASE/'2026-12-22-division-1077'
PLAN = '399341aa4d362733536a7b06c174b666552469f9f0b4784509f17c5b59db9ec2'
ISSUED = 'eab61e36c7dadd8d7dc8b91a5e0e043fd04adf7fdb6e6ff5a624ea59c7a078d3'
SOURCE = '0187f3898bc654970ef103e6aadcdc31b6b127b35f4cece5610bfe7011de4eb7'
COLS = [13,14,17,18,19,20,21,22,23,24,25,26,27,29]
SCALES = [.5,.5,.15,.15,.3,.3,.3,.3,.5,.5,1.,.3,.3,1.]
FITS = ['no_alfi','shuffled','no_consistency','plain','other','physical','joint']
NAMES = ['state1077_'+k for k in (*FITS[:5],'tree','full','rotate','start','physical')]+['state1077']
SEEDS = (1077,2077)


def freeze(key,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    b.checked(Path('docs/division1077_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/(key+'.sha256'),pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)


def boxes(rows):
    by_key = defaultdict(list)
    for r in rows:
        by_key[r['ID'],int(r['ImNo'])].append(r)
    geometry,labels,spans,parents = {},{},{},{}
    frames = defaultdict(list)
    for (name,t),group in sorted(by_key.items(),key=lambda g:g[0][1]):
        if len(group)!=1:
            continue
        row, = group
        x,y,w,h = [float(row[k]) for k in ('xmin','ymin','width','height')]
        assert min(w,h)>0 and row['Class'] in ('Interphase','Mitosis')
        geom = np.array([x+w/2,y+h/2,np.log(w*h),abs(np.log(w/h))])
        geometry[name,t] = geom
        labels[name,t] = float(row['Class']=='Mitosis')
        frames[t].append(geom[2:])
        spans.setdefault(name,[]).append(t)
        parents.setdefault(name,row['Parent'])
    centers = {k:np.median(v,axis=0) for k,v in frames.items()}
    features,phase = [],[]
    for name,t in geometry:
        # A hole anywhere between half-hour landmarks invalidates the path.
        if not all((name,i) in geometry for i in range(t-16,t)):
            continue
        path = np.array([geometry[name,i] for i in range(t,t-17,-4)])
        shape = path[:,2:]
        motion = path[:,:2]/np.exp(centers[t][0]/2.)
        speeds = np.linalg.norm(np.diff(motion,axis=0),axis=1)
        net = np.linalg.norm(motion[0]-motion[-1])
        features.append(np.r_[shape[0]-centers[t],shape[0]-shape[1],shape[0]-shape[-1],
                              shape[0]-shape.max(0),speeds[0],speeds[1:].mean(),net,
                              np.ptp(shape[1:],axis=0),net/max(speeds.sum(),1.e-8)])
        phase.append(labels[name,t])
    # Lineage quality is diagnostic only. Parent links never enter features.
    links = [(p,k) for k,p in parents.items() if p!='0']
    adjacent = Counter(p for p,k in links if p in spans and spans[p][-1]+1==spans[k][0])
    counts = dict(records=len(rows),frames=len(frames),tracks=len(spans),eligible=len(features),
                  mitotic=int(sum(phase)),ambiguous=len(by_key)-len(geometry),
                  gaps=sum(int(np.sum(np.diff(times)!=1)) for times in spans.values()),
                  parent_links=len(links),missing_parent=sum(p not in spans for p,k in links),
                  immediate_binary=sum(n==2 for n in adjacent.values()))
    return np.array(features),np.array(phase),counts


def rank(x,n):
    out = np.empty(x.shape,np.float32)
    for j,col in enumerate(x.T):
        ref = np.sort(col[:n])
        mid = .5*(ref.searchsorted(col)+ref.searchsorted(col,'right'))
        out[:,j] = ndtri((mid+.5)/(n+1)).clip(-4,4)
    return out


def shuffle_motion(x,field,hour):
    z = x.copy()
    for ix in old.images(field,hour):
        z[np.ix_(ix,[8,9,10,13])] = x[np.ix_(np.roll(ix,1),[8,9,10,13])]
    return z


def auxiliary():
    root = HOME/'public'
    receipt = json.loads(b.checked(root/'receipt.json',SOURCE).read_bytes())
    assert receipt['license']['name']=='CC0' and len(receipt['members'])==8
    groups,stats = [],{}
    for name,meta in receipt['members'].items():
        with b.checked(root/name,meta['sha256']).open() as f:
            x,y,audit = boxes(list(csv.DictReader(f)))
        assert x.shape==(len(y),14) and np.isfinite(x).all()
        groups.append((x,y))
        stats[name] = audit
    rng = np.random.default_rng(1077)
    return dict(raw=np.vstack([x for x,y in groups]),z=np.vstack([rank(x,len(y)) for x,y in groups]),
                y=np.concatenate([y for x,y in groups]),
                shuffled=np.concatenate([rng.permutation(y) for x,y in groups]),stats=stats)


def packet(site,folder,pin):
    receipt = json.loads(b.checked(folder/'issued.json',pin).read_bytes())
    return b.load(b.checked(folder/(site+'.npz'),receipt['sites'][site]['file']))


def inputs(site,index,prior,anchor,beta):
    steps,p,y,_,ids,_ = old.read(site,prior,anchor)
    n = len(y)
    change = np.concatenate([old.design(steps[ix],p[ix],index,'joint')@beta for ix in old.batches(n)])
    offset = logit(p[:n])+.7*change.clip(-1.5,1.5)
    files = last.origin.source(site)
    prefix = '2026-12-14-division-live-history/'+site+'/'
    def fetch(k):
        file = prefix+k+'.npz'
        return b.load(b.checked(b.BASE/file,files[file]))
    pilot = fetch('pilot')
    rows = np.flatnonzero(np.isin(pilot['x'][:,0],np.arange(24,48,2)))
    np.testing.assert_array_equal(y,pilot['lag'][rows]>0)
    train = pilot['x'][rows][:,COLS]
    field,hour = pilot['field'][rows],pilot['x'][rows,0]
    del pilot
    query = fetch('query')
    q = query['x']
    assert set(query)=={'x','key','field'} and q.shape==(len(p)-n,30)
    for a,c in [('field',query['field']),('key',query['key']),('hour',q[:,0]),('birth',q[:,2])]:
        np.testing.assert_array_equal(ids[a],c)
    raw = np.vstack([train,q[:,COLS]])
    z = rank(raw,n)
    physical = (raw/SCALES).clip(-4,4).astype(np.float32)
    probes = []
    for folder,pin,name in [(last.HOME,ISSUED,'pairs1068_far'),
                            (last.origin.HOME,last.BANK[1058],'link1058_position')]:
        archive = packet(site,folder,pin)
        for k in ids:
            np.testing.assert_array_equal(archive[k],ids[k])
        probes.append(archive['pred'][:,list(archive['names']).index(name)])
    start = .5*(probes[0]+probes[1])
    assert np.all((start>0.)&(start<1.)) and len(start)==b.SITES[site][0]
    return dict(n=n,z=z,physical=physical,y=y,offset=offset,start=start,ids=ids,
                field=field,hour=hour,phase=(p-.1)/(p+.1))


def training_panels(skip):
    return [s for s in b.SITES if skip is None or s.startswith('Clemson')!=skip.startswith('Clemson')]


class State(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(14,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.phase = nn.Linear(24,1)
        self.consistent = nn.Linear(24,1)
        self.split = nn.Linear(48,1)

    def delta(self,x,p):
        z = self.features(x)
        return self.split(torch.cat((z,z*p[:,None]),dim=1)).flatten()


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


def train(samples,aux,mode,seed,skip,steps=900):
    physical = mode=='physical'
    feature = 'physical' if physical else 'z'
    library = tensor((aux['raw']/SCALES).clip(-4,4) if physical else aux['z'])
    status = tensor(aux['shuffled' if mode=='shuffled' else 'y'])
    panels = [samples[k] for k in training_panels(skip)]
    rows = lambda k: np.concatenate([s[k][:s['n']] for s in panels])
    x,p,y,r = [tensor(rows(k)) for k in (feature,'phase','y','offset')]
    shuffled = tensor(np.vstack([shuffle_motion(s[feature][:s['n']],s['field'],s['hour']) for s in panels]))
    weight = np.concatenate([np.full(s['n'],s['n']**-.5) for s in panels])
    rng = np.random.default_rng(seed)
    draw = rng.choice(len(weight),(steps,512),p=weight/weight.sum())
    phase_draw = rng.integers(len(status),size=(steps,128))
    torch.manual_seed(seed)
    net = State()
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    trace = []
    for j,(ix,a) in enumerate(zip(draw,phase_draw,strict=True)):
        if j==720:
            opt.param_groups[0]['lr'] = .0006
        loss = bce(r[ix]+net.delta(x[ix],p[ix]),y[ix])
        if mode not in ('plain','no_alfi'):
            phase = net.phase(net.features(library[a])).flatten()
            loss = loss+.035*bce(phase,status[a])
        if mode not in ('plain','no_consistency'):
            pair = torch.cat((x[ix],shuffled[ix]))
            logit_pair = net.consistent(net.features(pair)).flatten()
            target = torch.arange(len(pair))<len(ix)
            loss = loss+.035*bce(logit_pair,target.float())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.step()
        if j%100==0 or j+1==steps:
            trace.append(loss.item())
    return net,np.asarray(trace)


def tree(samples):
    features,targets,weights = [],[],[]
    largest = max(s['n'] for s in samples.values())
    for s in samples.values():
        n = s['n']
        x = np.c_[s['z'],s['z']*s['phase'][:,None]]
        p = expit(s['offset'])
        w = p*(1.-p)
        x -= (w@x[:n])/w.sum()
        features.append(np.round(x[:n],6))
        s['tree_x'] = np.round(x[n:],6)
        weights.append(w*np.sqrt(largest/n))
        targets.append((s['y']-p)/np.maximum(.001,w))
    est = HistGradientBoostingRegressor(max_iter=50,learning_rate=.08,max_leaf_nodes=15,min_samples_leaf=100,
                         l2_regularization=16,max_bins=63,random_state=1068,early_stopping=False)
    est.fit(np.vstack(features),np.concatenate(targets),sample_weight=np.concatenate(weights))
    for s in samples.values():
        s['changes']['tree'] = est.predict(s.pop('tree_x'))
    nodes = [np.column_stack([stage[0].nodes[k] for k in
            ('feature_idx','num_threshold','left','right','is_leaf','value')]) for stage in est._predictors]
    return dict(root=est._baseline_prediction,splits=np.vstack(nodes),lengths=[len(v) for v in nodes])


def compose(s):
    r = logit(s['start'])
    def transform(k,w=.5):
        return expit(r+w*s['changes'][k].clip(-1.5,1.5))
    joint = transform('joint')
    rotate = s['start']+old.rotate(joint-s['start'],s['ids'])
    return np.column_stack([*[transform(k) for k in FITS[:5]],transform('tree'),transform('joint',1.),
                            rotate.clip(0,1),s['start'],transform('physical'),joint])


def load():
    prior = json.loads(b.checked(old.PILOT/'issued.json',old.PRIOR).read_bytes())
    anchor = json.loads(b.checked(old.PATHS/'issued.json',old.ANCHOR).read_bytes())
    earlier = json.loads(b.checked(old.HOME/'issued.json',last.seed.ISSUED).read_bytes())
    beta = b.load(b.checked(old.HOME/'model.npz',earlier['model']))['joint']
    return {s:inputs(s,i,prior,anchor,beta) for i,s in enumerate(b.SITES)}


def issue(pin):
    freeze('frozen',pin)
    aux = auxiliary()
    print(aux['stats'],flush=True)
    samples = load()
    for s in samples.values():
        s['changes'] = {}
    params = tree(samples)
    for mode in FITS:
        for skip in (['Granada','Clemson20'] if mode=='other' else [None]):
            saved = []
            for seed in SEEDS:
                net,trace = train(samples,aux,mode,seed,skip)
                key = f'{mode}_{skip}_{seed}_'
                params.update({key+k:v.detach().numpy() for k,v in net.state_dict().items()})
                params[key+'trace'] = trace
                saved.append(net)
                print(key,trace[-1],flush=True)
            with torch.no_grad():
                for site,s in samples.items():
                    if skip and site in training_panels(skip):
                        continue
                    n = s['n']
                    z = s['physical' if mode=='physical' else 'z'][n:]
                    p = tensor(s['phase'][n:])
                    s['changes'][mode] = np.mean([net.delta(tensor(z),p).numpy() for net in saved],0)
    with (HOME/'model.npz').open('xb') as f:
        np.savez(f,**params)
    sites = {}
    for site,s in samples.items():
        pred = compose(s)
        assert pred.shape==(len(s['start']),len(NAMES)) and np.isfinite(pred).all()
        file = HOME/(site+'.npz')
        with file.open('xb') as f:
            np.savez(f,**s['ids'],pred=pred,names=NAMES)
        sites[site] = dict(file=b.digest(file),pilot=s['n'],queries=len(pred))
    freeze('frozen',pin)
    record = dict(study=1077,plan=PLAN,lock=pin,prior=ISSUED,auxiliary=SOURCE,alfi=aux['stats'],
                  model=b.digest(HOME/'model.npz'),sites=sites,names=NAMES)
    print('Issued',old.save(HOME/'issued.json',record),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    issue(sys.argv[1])
