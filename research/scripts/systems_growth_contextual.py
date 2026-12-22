"""933. Learn to pool an irregular set of other lines at the same two doses."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from scripts import systems_growth_factors_score as prior

base = prior.base
source = prior.src.source
history = prior.src.prior.src
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-contextual'
PLAN = 'f4ddd39db6655397f2dc24c0529aeab0c675f734046091a0b7026e09d225b03d'
PARENT = 'de5e9973016fe20b9d11d7bc6c18c29c8ee9adf6541ac6a687f43e10a2a5dc5a'
NAMES = ['visible933','hidden933','pool933','dense933','uniform933','unthinned933',
         'displaced933','no_curve933','contextual933']


def block(rows,raw,y,fits,start):
    """Match the two doses exactly, collapse repeats, then align the two curves."""
    n = len(y)
    groups,line = prior.src.codes(rows)
    flip = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
    singles = np.where(flip[:,None,None],raw[:,::-1,:3],raw[:,:,:3]).reshape(-1,6)
    lo,med,hi = fits.T
    z = np.column_stack([singles,med,med-lo,hi-med])
    support = pd.DataFrame(np.column_stack([z[:n],y-med[:n]])).groupby(
        [groups[:n],line[:n]],sort=True).median()
    lookup = support.groupby(level=0).indices
    donor = support.to_numpy()
    extra = np.arcsinh(np.column_stack([med[n:]-start,z[n:,7:]])/10.)
    count = np.zeros(len(start),int)
    table = np.zeros((len(start),60,15),np.float32)
    for k,j in pd.Series(groups[n:]).groupby(groups[n:]).indices.items():
        i = lookup.get(k,[])
        count[j] = len(i)
        if len(i)<3:
            continue
        assert np.intersect1d(support.index.get_level_values(1)[i],line[n+j]).size==0
        q,d = z[n+j,None],donor[i]
        diff = abs(np.arcsinh((q[:,:,:6]-100.)/30.)-np.arcsinh((d[:,:6]-100.)/30.))
        a,b = np.split(diff,2,axis=2)
        delta = np.arcsinh((q[:,:,6:]-d[:,6:9])/10.)
        table[j,:len(i),:12] = np.concatenate([a+b,abs(a-b),delta,abs(delta)],axis=2)
        e = d[:,9]/10.
        table[j,:len(i),12:] = np.column_stack([np.arcsinh(e),e.clip(-5,5),abs(np.arcsinh(e))])
    extra[count<3] = 0.
    assert np.isfinite(table).all() and np.isfinite(extra).all()
    return extra,table,count


def subset(n,rng,thin):
    # Independent random priority within each observed set gives a uniform subset.
    caps = rng.choice([6,15,30,60],len(n))
    keep = (n>=3)&(rng.random(len(n))>=.35)
    valid = np.arange(60)<n[:,None]
    priority = rng.random(valid.shape)
    if thin:
        order = np.argsort(np.where(valid,priority,2.),axis=1)
        valid &= np.argsort(order,axis=1)<caps[:,None]
    return valid&keep[:,None]


def cycle(z,n):
    out = z.clone()
    i,j = torch.where(torch.arange(z.shape[1])<n[:,None])
    out[i,j,12:] = z[i,(j-1)%n[i],12:]
    return out


class Pool(nn.Module):
    def __init__(self,uniform):
        super().__init__()
        self.uniform = uniform
        self.score = nn.Sequential(nn.Linear(15,16),nn.SiLU(),nn.Linear(16,3))
        self.predict = nn.Sequential(nn.Linear(137,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),
                                     nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,x,z,n,valid=None):
        if valid is None:
            valid = torch.arange(z.shape[1])<n[:,None]
        logits = torch.zeros((*z.shape[:2],3)) if self.uniform else self.score(z)
        weights = logits.masked_fill(~valid[:,:,None],-1.e6).transpose(1,2).softmax(2)
        summary = torch.bmm(weights,z).flatten(1)
        # Entirely masked rows use a finite placeholder, then receive the exact zero vector.
        donor = torch.cat([x[:,88:],torch.log1p(n[:,None]),summary],1)
        return self.predict(torch.cat([x[:,:88],donor*(n>=3)[:,None]],1))[:,0]


@torch.no_grad()
def infer(model,x,z,n,controls):
    parts = []
    for i in range(0,len(n),512):
        sl = slice(i,i+512)
        a,b,c = x[sl],z[sl],n[sl]
        values = [model(a,b,c),model(a,b,torch.zeros_like(c))]
        if controls:
            plain = b.clone()
            plain[:,:,:6] = 0.
            values += [model(a,cycle(b,c),c),model(a,plain,c)]
        parts.append(torch.stack(values,1))
    return torch.cat(parts).numpy()


def train(x,z,n,y,w,mode,seed,folder):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Pool(mode=='uniform')
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,1500,eta_min=.00005)
    snapshots = []
    test = slice(len(y),None)
    for step in range(1,1501):
        ids = rng.choice(len(y),256,p=w)
        mask = torch.from_numpy(subset(n[ids],rng,mode!='dense'))
        v = net(x[ids],z[ids],mask.sum(1),mask)
        loss = nn.functional.smooth_l1_loss(v,y[ids],beta=.1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1200,1350,1500):
            np.savez(folder/f'{mode}_{seed}_{step}.npz',**{k:t.numpy() for k,t in net.state_dict().items()})
            snapshots.append(infer(net,x[test],z[test],torch.from_numpy(n[test]),mode=='full'))
    print(mode,seed,flush=True)
    return np.mean(snapshots,axis=0,dtype=np.float64)


def assemble(anchor,components):
    shown,hidden,pool,blank,dense,off,rotated,plain = components.T
    corrections = np.column_stack([pool-blank,dense-off,rotated-hidden,plain-hidden,shown-hidden])
    return np.column_stack([shown,hidden,pool,dense,anchor[:,None]+.5*corrections])


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_contextual_plan.md'))==PLAN
    banks = prior.load(PARENT)
    target = OUT/'issued'
    target.mkdir()
    packets,anchors = [],[]
    for phase in ('development','held'):
        for site,(frame,labels,values) in banks.items():
            rows,raw,y,x,residual,w = source.data(site,phase)
            if phase=='held':
                np.testing.assert_array_equal(rows.center.to_numpy()[len(y):],frame.center)
                anchors.append(.5*(values[:,labels.index('no_noise897')]+values[:,labels.index('raw906')]))
            key = site+'_'+phase+'.npz'
            with np.load(history.OUT/'issued'/key) as f:
                np.testing.assert_array_equal(np.r_[f['support'],f['ids']],rows.center)
                np.testing.assert_array_equal(f['fold'],history.assignment(rows,len(y)))
                np.testing.assert_array_equal(f['start'],x[:,84])
                extra,table,count = block(rows,raw,y,f['fits'],x[:,84])
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     x=x,offset=residual,weight=w,extra=extra,table=table,count=count)
            packets.append((x,residual,w,extra,table,count))
            print(key,int((count>=3).sum()),float(np.median(count)),flush=True)
    raw,offset,weight,extra,table,count = zip(*packets)
    y = torch.tensor(np.concatenate(offset[:2]),dtype=torch.float32)
    w = np.concatenate(weight[:2])
    start = np.concatenate(offset[2:])
    x = np.vstack(raw)
    lo,mid,hi = np.quantile(x[:len(y)],[.25,.5,.75],axis=0)
    x = torch.tensor(np.column_stack([np.arcsinh((x-mid)/np.maximum(hi-lo,1.)),np.vstack(extra)]),
                     dtype=torch.float32)
    z = torch.from_numpy(np.vstack(table))
    n = np.concatenate(count)
    del packets,table
    outputs = []
    for mode in ('full','uniform','dense'):
        fits = [train(x,z,n,y,w,mode,seed,target) for seed in (9330,9331)]
        outputs.append(start[:,None]+10.*np.mean(fits,axis=0))
    full,pool,dense = outputs
    components = np.column_stack([full[:,:2],pool,dense,full[:,2:]])
    anchor = np.concatenate(anchors)
    pred = assemble(anchor,components)
    missing = n[len(y):]<3
    np.testing.assert_array_equal(pred[missing,-1],anchor[missing])
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,_,old)),new,activations in zip(banks.items(),np.split(pred,[11187]),
                                                 np.split(components,[11187]),strict=True):
        prior.src.network.prior.unique(np.column_stack([old,new]))
        np.savez(target/(site+'.npz'),ids=r.center.to_numpy(),names=NAMES,values=new,components=activations)
    files = {f.name:base.digest(f) for f in sorted(target.glob('*.npz'))}
    assert len(files)==24
    receipt = dict(study=933,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
