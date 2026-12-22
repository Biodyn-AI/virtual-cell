"""891. Predict departures from single-agent growth with a symmetric interaction tensor."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from scripts import systems_growth_context_score as context

base = context.base
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-surface'
PLAN = 'fd77a16a50cbbe542b668e32a4cfb65e3c7c4ee5ee8063bb04f0e818b43f546c'
PARENT = 'e3076fa7a63cde0857223bb4c54ca767ed640004e891a5011f0217a1d084c178'
NAMES = ['direct891','direct_pair891','pair891','empty891','permuted891',
         'tree891','tree_pair891','tree_empty891','surface891']
READINGS = [k+str(j) for k in 'ab' for j in range(3)]


def separate(support,query):
    base.separate(support,query)
    keys = ['center']+['r'+str(i) for i in range(8)]
    if np.intersect1d(support[keys].to_numpy(),query[keys].to_numpy()).size:
        raise ValueError('Overlapping raw record')


def data(site,phase):
    reader = base.release('nci_unmeasured_issued',base.ROSTER,manifest='release.sha256')
    frame = pd.read_pickle(reader(site+'_masked.pkl')).set_index('center',drop=False)
    assert frame.loc[frame.newplate,'response'].isna().all() and frame.index.is_unique
    roster,x,start,w = base.packet(site,phase)
    with np.load(reader(phase+'/'+site+'_inputs.npz')) as z:
        support = frame.loc[z['training_ids']]
        query = frame.loc[z['ids']]
        y = z['y']
        assert len(y)==dict(FF=(115600,139218),FG=(119892,144300))[site][phase=='held']
        assert not support.newplate.any() and (query.newplate==(phase=='held')).all()
        np.testing.assert_array_equal(support.response,y)
        np.testing.assert_array_equal(query.center,roster.center)
        for group,key in [(support,'x'),(query,'q')]:
            np.testing.assert_array_equal(group[READINGS],z[key][:,:6])
        if phase=='development':
            np.testing.assert_allclose((query.response-x[:,84])/10.,start,rtol=0.,atol=1.e-10)
    separate(support,query)
    rows = pd.concat([support,query],ignore_index=True).drop(columns=['response'])
    a,b = [rows[[k+'0',k+'1',k+'2','dose_'+k]].to_numpy(dtype=float) for k in 'ab']
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(y).all()
    return rows,np.stack([a,b],1),y,x,start,w


def coding(rows,n):
    """Code by training identities only. Zero denotes any unseen level."""
    def code(values):
        levels = sorted(set(values[:n]))
        return pd.Index(levels).get_indexer(values)+1
    line = code(rows.line.to_numpy())
    both = rows[['first','second']].to_numpy().ravel()
    levels = sorted(set(both[:2*n]))
    drugs = pd.Index(levels).get_indexer(both).reshape(-1,2)+1
    pair = code(rows.pair.to_numpy())
    day = code((rows.line.astype(str)+'|'+rows.date.astype(str)).to_numpy())
    sizes = [line.max()+1,len(levels)+1,pair.max()+1,day.max()+1]
    return np.column_stack([line,drugs,pair,day]),sizes


class Tensor(nn.Module):
    def __init__(self,sizes,triple):
        super().__init__()
        self.triple = triple
        self.cell,self.drug,self.pair,self.day = [nn.Embedding(int(n),d,padding_idx=0)
                                                  for n,d in zip(sizes,[16,16,1,1],strict=True)]
        for embedding in [self.pair,self.day]:
            nn.init.zeros_(embedding.weight)
        self.lower = nn.Parameter(torch.full((16,),.03))
        self.loading = nn.Parameter(torch.full((16,),.03))
        self.mono = nn.Sequential(nn.Linear(49,32),nn.SiLU(),nn.Linear(32,3))
        self.response = nn.Sequential(nn.Linear(14,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,ids,x):
        line = self.cell(ids[:,0])
        drug = self.drug(ids[:,1:3])
        shared = line[:,None]*drug
        profile = self.mono(torch.cat([line[:,None].expand_as(drug),drug,shared,x[:,:,3:]],2))
        a,b = torch.cat([x,profile],2).unbind(1)
        shape = self.response(torch.cat([a+b,abs(a-b)],1))[:,0]
        partner = torch.clamp(1+.3*torch.sinh(x[:,:,1]),.15,1.).flip(1)
        low = ((shared*self.lower).sum(2)*partner).sum(1)/4
        higher = (self.loading*line*(drug[:,0]*drug[:,1])).sum(1)/4
        if not self.triple:
            higher = torch.zeros_like(higher)
        parts = torch.stack([shape,self.pair(ids[:,3])[:,0],self.day(ids[:,4])[:,0],low,higher],1)
        return parts,profile


def train(rows,raw,y,triple,seed,*,steps=1600,save=(1200,1400,1600),batch=768):
    n = len(y)
    codes,sizes = coding(rows,n)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Tensor(sizes,triple)
    ids = torch.as_tensor(codes,dtype=torch.long)
    x = torch.tensor(raw,dtype=torch.float32)
    x[:,:,:3] = torch.asinh((x[:,:,:3]-100)/30)
    x[:,:,3] = (x[:,:,3]+6.)/2.
    a,b = raw[:,:,1].T
    expected = np.where(np.minimum(a,b)<0,np.minimum(a,b),np.minimum(100,a)*np.minimum(100,b)/100.)
    target = torch.as_tensor((y-expected[:n])/10.,dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(),lr=.008)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0004)
    forecasts = []
    for step in range(1,steps+1):
        ix = rng.integers(n,size=batch)
        part,mono = model(ids[ix],x[ix])
        loss = nn.functional.smooth_l1_loss(part.sum(1),target[ix],beta=.2)
        loss += .25*nn.functional.smooth_l1_loss(mono,x[ix,:,:3],beta=.2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        decay.step()
        if step in save:
            with torch.no_grad():
                part,mono = model(ids[n:],x[n:])
                switch = torch.sign(x[n:,0,1]-x[n:,1,1])[:,None]
                mid = mono.mean(1)
                shift = switch*(mono[:,0]-mono[:,1])/2
                forecasts.append(torch.cat([10*part,mid+shift,mid-shift],1).numpy())
    features = np.mean(forecasts,axis=0,dtype=np.float64)
    return np.column_stack([expected[n:]+features[:,:5].sum(1),features])


def calibrate(x,y,w,start,full,pair,shuffled):
    def scale(a):
        lower,mid,upper = np.quantile(a[:len(y)],[.25,.5,.75],axis=0)
        return np.arcsinh((a-mid)/np.maximum(1.,upper-lower))
    original = scale(x)
    outputs = [full[len(y):,0],pair[len(y):,0]]
    trees = []
    for name,q in [('pair',pair),('empty',np.zeros_like(full)),('permuted',shuffled),('tensor',full)]:
        table = np.column_stack([original,scale(q)])
        nets = [context.src.train(table,y,w,0.,seed)[0] for seed in range(8912,8916)]
        outputs.append(start+10*np.mean(nets,axis=0))
        if name!='permuted':
            predictions = []
            for seed,(steps,leaves) in enumerate([(110,15),(160,9)],8850):
                model = context.src.HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
                    max_iter=steps,max_leaf_nodes=leaves,min_samples_leaf=100,l2_regularization=2.,
                    early_stopping=False,random_state=seed)
                model.fit(table[:len(y)],y,sample_weight=len(y)*w)
                predictions.append(model.predict(table[len(y):]))
            trees.append(start+10*np.mean(predictions,axis=0))
        print('Calibrated',name,flush=True)
    return np.column_stack([*outputs[:-1],trees[2],trees[0],trees[1],outputs[-1]])


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/repeat_systems_growth_surface_plan.md'))==PLAN
    banks = context.load(PARENT)
    target = OUT/'issued'
    target.mkdir()
    files,blocks = {},[]
    for phase in ('development','held'):
        for site in ('FF','FG'):
            t = time.monotonic()
            rows,raw,y,x,start,w = data(site,phase)
            estimates = []
            for triple in (True,False):
                a = np.mean([train(rows,raw,y,triple,seed) for seed in (8910,8911)],axis=0)
                estimates.append(a)
            full,pair = estimates
            assert np.isfinite(full).all() and np.isfinite(pair).all() and (pair[:,5]==0).all()
            key = site+'_'+phase+'.npz'
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     full=full,pair=pair)
            files[key] = base.digest(target/key)
            blocks.append((x,start,w,full,pair,np.random.default_rng(891).permutation(full)))
            print('Latent',key,len(y),len(x),round(time.monotonic()-t,1),flush=True)
    x,s,w,full,pair,shuffled = zip(*blocks)
    pred = calibrate(np.vstack(x),np.concatenate(s[:2]),np.concatenate(w[:2]),
                     np.concatenate(s[2:]),np.vstack(full),np.vstack(pair),np.vstack(shuffled))
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,_,old)),new in zip(banks.items(),np.split(pred,[11187]),strict=True):
        context.src.prior.unique(np.column_stack([old,new]))
        name = site+'.npz'
        np.savez(target/name,ids=r.center.to_numpy(),names=NAMES,values=new)
        files[name] = base.digest(target/name)
    receipt = dict(study=891,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
