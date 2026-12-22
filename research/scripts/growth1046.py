"""Learn which measured historical dose surfaces predict a purged forecast error."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scripts import growth1039 as prev
from scripts import systems_growth_geometry as grid

base = prev.base
OUT = prev.ROOT/'2026-12-21-growth-1046'
PLAN = Path('docs/growth1046_plan.md')
PRIOR = '3862014025898c352dcc2f0e4514533e33dba3a1a52a5b5dbbe8d726ab9b9b65'
PINS = dict(issued=PRIOR,history=grid.HISTORY,roster=base.ROSTER,training=base.FEATURE,
            linked=prev.PINS['consensus_linked'])
SINGLES = ['a0','a1','a2','b0','b1','b2']
WIDTH = 16
SEEDS = (1046,2046,3046)
MODES = ['hidden','center','permuted','no_day','no_drug','no_pair','uniform','full']
NAMES = [k+'1046' for k in ('start','middle','rotated','no_day','no_drug','no_pair',
                             'uniform','direct','pointwise','attention')]


def graph(rows,growth,refs):
    """Five disjoint edge types. Only the historical rows carry measured grid values."""
    n,m = len(growth),len(refs)
    assert len(rows)==n+m
    flip = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
    singles = rows[SINGLES].to_numpy(dtype=float).reshape(-1,2,3).copy()
    singles[flip] = singles[flip,::-1]
    expected = grid.independent(singles)
    aligned = np.where(flip[:n,None,None],growth.transpose(0,2,1),growth)
    deviations = np.arcsinh((aligned-expected[:n])/15.).reshape(-1,9)
    x = np.arcsinh((100.-singles)/25.).reshape(-1,6)
    tokens = pd.MultiIndex.from_arrays([pd.concat([rows['first'],rows.second]),
                                       pd.concat([rows.dose_a,rows.dose_b])])
    a,b = pd.factorize(tokens,sort=True)[0].reshape(2,-1)
    line = pd.factorize(rows.line)[0]
    day = pd.factorize(rows.date)[0]
    ids = rows.center.to_numpy()
    assert min(a.min(),b.min(),day.min(),line.min())>=0

    def groups(u,v):
        return pd.Series(u).groupby([u,v],sort=False).indices
    pair = groups(np.minimum(a[:n],b[:n]),np.maximum(a[:n],b[:n]))
    drugs = groups(np.tile(line[:n],2),np.r_[a[:n],b[:n]])
    dates = groups(line[:n],day[:n])
    empty = np.array([],int)
    counts = np.zeros((m,5),int)
    indices = np.full((m,5,8),-1,dtype=np.int32)
    for i in range(n,n+m):
        other = pair.get((min(a[i],b[i]),max(a[i],b[i])),empty)
        shared = np.concatenate([drugs.get((line[i],k),empty) for k in (a[i],b[i])])%n
        same = dates.get((line[i],day[i]),empty)
        rest = same[(a[same]!=a[i])&(b[same]!=a[i])&(a[same]!=b[i])&(b[same]!=b[i])]
        groups_i = (other[day[other]==day[i]],other[day[other]!=day[i]],
                    shared[day[shared]==day[i]],shared[day[shared]!=day[i]],rest)
        for j,candidates in enumerate(groups_i):
            if len(candidates):
                distance = np.sum((x[candidates]-x[i])**2,axis=1)
                nearest = candidates[np.lexsort((ids[candidates],distance))[:8]]
                indices[i-n,j,:len(nearest)] = nearest
                counts[i-n,j] = len(candidates)
    mean = refs.mean(1)
    query = np.column_stack([x[n:],np.arcsinh((refs-mean[:,None])/5.),
                             np.arcsinh((expected[n:,1,1]-mean)/15.),
                             np.arcsinh((100.-mean)/25.),np.log1p(counts)/3.])
    donor = np.column_stack([x[:n],deviations])
    assert np.isfinite(query).all() and np.isfinite(donor).all()
    return dict(ids=ids[n:],support=ids[:n],query=query,donor=donor,counts=counts,indices=indices)


class Attention(nn.Module):
    """Keys depend on measured singles. Values carry aligned historical grid errors."""
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH,80)
        self.key = nn.Linear(6,16)
        self.value = nn.Sequential(nn.Linear(17,32),nn.SiLU(),nn.Linear(32,16))
        self.readout = nn.Sequential(nn.Linear(WIDTH+80,64),nn.SiLU(),nn.Linear(64,32),
                                     nn.SiLU(),nn.Linear(32,1))

    def forward(self,q,donor,present,mode='train'):
        b = len(q)
        x,y = donor[...,:6],donor[...,6:]
        keys = self.key(x).view(b,5,8,2,8)
        queries = self.query(q).view(b,5,1,2,8)
        logits = (keys*queries).sum(-1)/np.sqrt(8.)
        if mode=='uniform':
            logits = torch.zeros_like(logits)
        # One null neighbor with zero value, including when a relation has no donors.
        logits = logits.masked_fill(~present.unsqueeze(-1),-torch.inf)
        null = torch.zeros_like(logits[:,:,:1])
        weights = torch.softmax(torch.cat([logits,null],2),dim=2)[:,:,:8]
        if mode=='permuted':
            count = present.sum(-1,keepdim=True).clamp(min=1)
            roll = (torch.arange(8)+1)%count
            y = y.gather(2,roll.unsqueeze(-1).expand_as(y))
        middle = torch.ones(b,5,1,1,dtype=q.dtype)
        if mode=='train':
            # Include missing-history and center-only examples in every fit.
            draw = torch.rand(b,1,1,1)
            middle *= (draw>=.20)&(torch.rand_like(middle)>=.15)
            full = middle*(draw>=.40)
        else:
            if mode=='hidden':
                middle.zero_()
            if mode=='no_day':
                middle[:,[0,2,4]] = 0.
            if mode=='no_pair':
                middle[:,:2] = 0.
            if mode=='no_drug':
                middle[:,2:4] = 0.
            full = middle*(mode!='center')
        observed = torch.cat([full.expand(-1,-1,1,4),middle,full.expand(-1,-1,1,4)],3)
        mask = torch.cat([middle,full],3).expand(-1,-1,8,-1)
        features = torch.cat([x,y*observed,mask],3)
        values = self.value(features).view(b,5,8,2,8)
        message = (weights.unsqueeze(-1)*values).sum(2).reshape(b,80)
        return self.readout(torch.cat([q,message],1)).flatten()


def fit(graphs,targets,weights,folder):
    # Offset only valid indices. A negative slot is masked out before attention.
    first,second = graphs
    right = second['indices']
    ids = torch.from_numpy(np.concatenate([first['indices'],
                        np.where(right<0,-1,right+len(first['donor']))]).astype('int64'))
    q = torch.tensor(np.vstack([g['query'] for g in graphs]),dtype=torch.float32)
    donor = torch.tensor(np.vstack([g['donor'] for g in graphs]),dtype=torch.float32)
    target = torch.tensor(targets/10.,dtype=torch.float32)
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Attention()
        optimizer = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
        trace = []
        for step in range(1200):
            if step==900:
                optimizer.param_groups[0]['lr'] = .0008
            rows = rng.choice(len(q),size=128,p=weights)
            edges = ids[rows]
            output = net(q[rows],donor[edges],edges>=0)
            loss = nn.functional.smooth_l1_loss(output,target[rows],beta=.15)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            trace.append(loss.item())
        np.savez(folder/f'weights{seed}.npz',trace=trace,
                 **{k:v.detach().numpy() for k,v in net.state_dict().items()})
        print('Seed',seed,'last 100 train losses',np.mean(trace[-100:]))
        nets.append(net.double().eval())
    return nets


@torch.no_grad()
def estimates(packet,nets):
    q = torch.from_numpy(packet['query'])
    d = torch.from_numpy(packet['donor'])
    indices = torch.from_numpy(packet['indices'].astype('int64'))
    predictions = []
    for first in range(0,len(q),256):
        block = slice(first,first+256)
        edges = indices[block]
        batch = (q[block],d[edges],edges>=0)
        predictions.append(np.column_stack([np.mean([net(*batch,k).numpy() for net in nets],0)
                                            for k in MODES]))
    return np.vstack(predictions)*10.


def history(site,phase,rows,refs):
    read = base.release('nci_unmeasured_issued',base.ROSTER,manifest='release.sha256')
    frame = pd.read_pickle(read(site+'_masked.pkl')).set_index('center',drop=False)
    assert frame.loc[frame.newplate,'response'].isna().all()
    with np.load(read(phase+'/'+site+'_inputs.npz')) as z:
        h,q = frame.loc[z['training_ids']],frame.loc[z['ids']]
        y = z['y']
        np.testing.assert_array_equal(y,h.response)
        np.testing.assert_array_equal(q.center,rows.center)
    base.separate(h,q)
    assert not h.newplate.any() and (q.newplate==(phase=='held')).all()
    assert not np.intersect1d(h[grid.WELLS],q[grid.WELLS]).size
    with np.load(grid.archived(site,'history')) as f:
        growth = grid.select(h,f,y)
    return graph(pd.concat([h,q],ignore_index=True),growth,refs)


def prior_packet(site,ids):
    receipt = Path('results/growth1039_issued.json')
    assert base.digest(receipt)==PRIOR
    path = prev.OUT/'issued'/(site+'.npz')
    assert base.digest(path)==json.loads(receipt.read_text())['files'][path.name]
    with np.load(path) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        p = dict(zip(z['names'],z['values'].T,strict=True))
        return p,z['counts']


def issue():
    torch.set_num_threads(1)
    assert __debug__ and PLAN.exists()
    folder = OUT/'issued'
    folder.mkdir()
    with prev.archived('consensus_linked','training.npz') as z:
        refs = z['pred']
    packets,targets,weights = [],[],[]
    sites = list(prev.calibration())
    start = 0
    for site,rows,_,y in sites:
        ref = refs[start:start+len(rows)]
        start += len(rows)
        packet = history(site,'development',rows,ref)
        np.savez(folder/(site+'_development.npz'),**packet)
        packets.append(packet)
        targets.append(y)
        weights.append(.5/rows.pair.nunique()/rows.groupby('pair').pair.transform('size').values)
        print(site,len(rows),'development',packet['counts'].mean(0))
    nets = fit(packets,np.concatenate(targets),np.concatenate(weights),folder)
    details = {}
    for site,_,rows,_ in sites:
        ref = refs[start:start+len(rows)]
        start += len(rows)
        packet = history(site,'held',rows,ref)
        raw = estimates(packet,nets)
        p,count = prior_packet(site,packet['ids'])
        anchor = p['timeless1039' if np.median(count)<30 else 'no_plate1039']
        # Contrast against a response-masked forward pass using the same edge keys.
        shift = .35*(raw[:,1:]-raw[:,[0]])
        pred = np.column_stack([anchor,anchor[:,None]+shift[:,:6],ref.mean(1)+raw[:,-1],
                          p['pointwise1039']+shift[:,-1],anchor+shift[:,-1]])
        assert np.isfinite(pred).all() and pred.shape==(len(rows),10)
        np.savez(folder/(site+'.npz'),**packet,names=NAMES,values=pred,raw=raw)
        details[site] = dict(coverage=(packet['counts']>0).sum(0).tolist(),
                         queries=len(rows),median_donors=np.median(count),
                         mean_change=float(np.mean(abs(shift[:,-1]))))
        print(site,details[site])
    assert start==len(refs)
    files = {f.name:base.digest(f) for f in sorted(folder.glob('*.npz'))}
    prev.write(folder/'issued.json',dict(study=1046,plan=base.digest(PLAN),inputs=PINS,
            lock=base.digest(OUT/'frozen.sha256'),files=files,names=NAMES,sites=details))


if __name__=='__main__':
    issue()
