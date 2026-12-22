"""877. Learn messages from the covariates of other queries, never their responses."""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell')
OUT = ROOT / 'analyses/2026-12-19-systems-growth-recovery'
BACKUP = ROOT / 'backups/2026-12-06-repeat-study/published_release_copies'
PLAN = '37d36253d4fbac07458255542bd0dd34ede9a4f55bd4a85fe6fb210ba4bcd482'
ROSTER = 'd822bf046dd23f38dab36555aa65953a2c0623eb7924599caad127145584b72b'
FEATURE = '7ba4c62bd2ef9cce481d04be2051872325e17670f7ec373d8a6e1061fdaba5d5'
BANK = '5c09762dd30b018c46c477f1d0795d9e1badc4220dd5470444842eb2c2710473'
SIZES = {'FF': (23075,11187,446,60,67,560), 'FG': (23795,3960,348,59,55,72)}
NAMES = ['anchor','communicating','disconnected','disconnected_blend','recovery']
KEYS = [['site','experiment','plate'],['site','line','date'],['site','pair']]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def release(stem,pin,prefix='',manifest='historical.sha256'):
    path = BACKUP / (stem+'_'+pin[:12]) / 'data'
    ledger = path / manifest
    if digest(ledger) != pin:
        raise ValueError('Archive manifest changed')
    hashes = {k:v for v,k in (r.split('  ',1) for r in ledger.read_text().splitlines())}
    def read(name):
        key = prefix+name
        file = path / key
        if key not in hashes or file.is_symlink() or digest(file) != hashes[key]:
            raise ValueError('Archive member changed '+name)
        return file
    return read


def separate(dev,held):
    for keys in (['line','pair'],['experiment','plate']):
        if pd.MultiIndex.from_frame(dev[keys]).isin(pd.MultiIndex.from_frame(held[keys])).any():
            raise ValueError('Shared '+str(keys))


def roster(site,phase):
    reader = release('nci_unmeasured_issued',ROSTER,manifest='release.sha256')
    rows = pd.read_csv(reader(phase+'/'+site+'_roster.csv.gz')).assign(site=site)
    assert rows.center.is_unique and not rows.isna().any().any()
    assert len(rows)==SIZES[site][int(phase=='held')]
    if phase=='held':
        assert tuple(rows[k].nunique() for k in ['pair','line','date','experiment'])==SIZES[site][2:]
    return rows


def previous(site,rows):
    reader = release('nci_vote_historical',BANK,'2026-12-17-nci-466/')
    with np.load(reader(site+'_issued.npz')) as z:
        np.testing.assert_array_equal(rows.center,z['ids'])
        labels,values = z['names'].tolist(),z['values']
    assert len(set(labels))==len(labels)==240 and labels[-1]=='vote_eb'
    assert values.shape==(len(rows),240) and np.isfinite(values).all()
    return labels,values


def packet(site,phase):
    reader = release('nci_replicates_historical',FEATURE,'2026-12-17-nci-replicates/')
    stem = site+'_'+phase
    rows = roster(site,phase)
    report = json.loads(reader(stem+'.json').read_text())
    assert report['queries']==len(rows)
    assert all(report[k]==0 for k in ('record_overlap','line_pair_overlap','plate_overlap'))
    with np.load(reader(stem+'.npz')) as z:
        dev = phase=='development'
        assert set(z.files)=={'ids','starts','weights','middle'} | ({'y'} if dev else set())
        np.testing.assert_array_equal(rows.center,z['ids'])
        x = np.column_stack([np.load(reader(stem+'_base0.npy')),z['starts'].T,
                             np.sort(z['middle'],axis=1)[:,::-1]])
        assert x.shape==(len(rows),88) and np.isfinite(x).all()
        w = .5 / rows.pair.nunique() / rows.groupby('pair').pair.transform('size').to_numpy()
        np.testing.assert_allclose(w,z['weights'],rtol=1.e-10)
        v = (z['y']-z['starts'][0])/10. if dev else z['starts'][0]
    assert v.shape==(len(rows),) and np.isfinite(v).all()
    return rows,x,v,w


class Graph:
    def __init__(self,rows):
        self.edges = []
        for keys in KEYS:
            code = rows.groupby(keys).ngroup().to_numpy()
            order = np.argsort(code,kind='stable')
            count = np.bincount(code)
            start = (count.cumsum()-count)[code]
            self.edges.append((torch.from_numpy(code),order,start,np.argsort(order),count[code]-1))

    def sample(self,ids,rng):
        peers,masks = [],[]
        for _,order,start,position,n in self.edges:
            # Choose slots in a segment of size n, skipping the row's own slot.
            slot = start[ids,None] + (rng.random((len(ids),2))*n[ids,None]).astype(int)
            slot += (slot>=position[ids,None]) & (n[ids,None]>0)
            peers.append(order[slot])
            masks.append(n[ids]>0)
        return np.stack(peers,axis=1),np.stack(masks,axis=1)

    def exact(self,z):
        parts = []
        for code,_,_,_,n in self.edges:
            sums = z.new_zeros((int(code.max())+1,z.shape[1])).index_add_(0,code,z)
            count = torch.from_numpy(n[:,None])
            parts.extend([(sums[code]-z)/count.clamp_min(1),(count>0).float()])
        return torch.cat(parts,dim=1)


def train(x,y,w,g,q,h,communicate,seed,*,steps=1800,tail=600,every=20,batch=512):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    neighbor_rng = np.random.default_rng(seed+100)
    encoder = nn.Sequential(nn.Linear(88,32),nn.SiLU(),nn.Linear(32,12),nn.Tanh())
    model = nn.Sequential(nn.Linear(88+39,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),
                          nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1))
    params = list(encoder.parameters())+list(model.parameters())
    opt = torch.optim.AdamW(params,lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
    a,b,u = (torch.as_tensor(z,dtype=torch.float32) for z in (x,y,q))
    issued = []
    for step in range(1,steps+1):
        ids = rng.choice(len(y),batch,p=w)
        if communicate:
            peers,mask = g.sample(ids,neighbor_rng)
            present = torch.from_numpy(mask[:,:,None]).float()
            means = encoder(a[peers]).mean(2)*present
            messages = torch.cat((means,present),dim=2).flatten(1)
        else:
            messages = a.new_zeros((batch,39))
        loss = nn.functional.smooth_l1_loss(model(torch.cat([a[ids],messages],1))[:,0],b[ids],beta=.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step>steps-tail and step%every==0:
            with torch.no_grad():
                messages = h.exact(encoder(u)) if communicate else a.new_zeros((len(q),39))
                issued.append(model(torch.cat([u,messages],1))[:,0].numpy())
    return np.mean(issued,axis=0,dtype=np.float64)


def issue():
    torch.set_num_threads(1)
    assert __debug__ and digest(Path('docs/repeat_systems_growth_recovery_plan.md'))==PLAN
    dest = OUT/'issued'
    dest.mkdir()
    d = [packet(s,'development') for s in SIZES]
    held = [packet(s,'held') for s in SIZES]
    anchors = []
    for site,(tr,*_),(query,*_) in zip(SIZES,d,held,strict=True):
        separate(tr,query)
        assert not set(tr.center)&set(query.center)
        labels,p = previous(site,query)
        anchor = sum(k*p[:,labels.index(name)] for k,name in zip(
            [.5,.25,.25],['curve_tree','analog_tree','base_ensemble'],strict=True))
        anchors.append(anchor)
    assert not set(held[0][0].pair)&set(held[1][0].pair)
    tr,x,y,w = zip(*d)
    query,q,start,_ = zip(*held)
    a,b = Graph(pd.concat(tr,ignore_index=True)),Graph(pd.concat(query,ignore_index=True))
    x,q = np.vstack(x),np.vstack(q)
    lo,mid,hi = np.quantile(x,[.25,.5,.75],axis=0)
    x,q = [np.arcsinh((t-mid)/np.maximum(1.,hi-lo)) for t in (x,q)]
    anchor = np.concatenate(anchors)
    estimates = []
    for enabled in (True,False):
        outputs = []
        for seed in range(8770,8774):
            t = time.monotonic()
            outputs.append(train(x,np.concatenate(y),np.concatenate(w),a,q,b,enabled,seed))
            print('Completed',enabled,seed,round(time.monotonic()-t,1),flush=True)
        estimates.append(np.concatenate(start)+10*np.mean(outputs,axis=0))
    graph,flat = estimates
    pred = np.column_stack([anchor,graph,flat,(flat+anchor)/2,(graph+anchor)/2])
    assert np.isfinite(pred).all()
    files = {}
    for site,frame,block in zip(SIZES,query,np.split(pred,[len(query[0])]),strict=True):
        name = site+'.npz'
        np.savez(dest/name,ids=frame.center.to_numpy(),names=NAMES,values=block)
        files[name] = digest(dest/name)
    receipt = dict(study=877,plan=PLAN,code=digest(Path(__file__)),files=files,roster=ROSTER,
                   feature=FEATURE,bank=BANK,torch=torch.__version__,numpy=np.__version__)
    (dest/'issued.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(digest(dest/'issued.json'))


if __name__=='__main__':
    issue()
