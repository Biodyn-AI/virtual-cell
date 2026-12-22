"""880. Tempered covariate transfer for two growth assay designs."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
import torch
from torch import nn

from scripts import systems_growth_recovery as base
from scripts import systems_growth_recovery_score as prior

OUT = base.ROOT/'analyses/2026-12-19-systems-growth-transport'
PLAN = 'b85b7c56ea6496953c3c0f38c4bccf982d7c6d1abd56e6895ea8f5d343f3682a'
PARENT = '713ee9c94d4d9c81227e7533e8138cad3523d0b86ed1fd96ce9d1a21cac81eb8'
NAMES = ['sparse880','dense880','matched880','uniform880','reverse880','median880',
         'uniform_blend880','reverse_blend880','median_blend880','transport']


def folds(pairs):
    return np.array([int(hashlib.sha256(('880:'+p).encode()).hexdigest()[:16],16)%5 for p in pairs])


def balance(weights,group,n):
    total = np.bincount(group,weights,minlength=n)
    if len(total)!=n or np.any(total<=0):
        raise ValueError('Missing design or center')
    return weights/total[group]/n


def tilt(w,site,p):
    if not ((p>=0)&(p<=1)).all():
        raise ValueError('Invalid membership probability')
    odds = p/np.maximum(1.-p,1.e-12)
    return balance(w*np.clip(np.sqrt(odds),.25,4.),site,2)


def transfer(x,rows,w,n,keep):
    site = (rows.site=='FG').to_numpy().astype(int)
    target = np.arange(len(site))>=n
    eligible = np.r_[np.ones(n,bool),keep]
    group = site+2*target
    split = folds(rows.pair)
    features = np.column_stack([x,site])
    probability = np.full(n,np.nan)
    for k in range(5):
        fit = eligible & (split!=k)
        test = split[:n]==k
        assert not set(rows.pair[fit])&set(rows.pair.iloc[:n][test])
        classifier = HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=7,learning_rate=.06,
            min_samples_leaf=60,l2_regularization=3.,early_stopping=False,random_state=880+k)
        mass = balance(w[fit],group[fit],4)
        np.testing.assert_allclose(np.bincount(group[fit],mass),.25)
        classifier.fit(features[fit],target[fit],sample_weight=mass*fit.sum())
        probability[test] = classifier.predict_proba(features[:n][test])[:,1]
    adjusted = tilt(w[:n],site[:n],probability)
    diagnostics = {}
    for j,key in enumerate(base.SIZES):
        index = site[:n]==j
        p = probability[index]
        weight = adjusted[index]
        raw = w[:n][index]*np.clip(np.sqrt(p/np.maximum(1-p,1.e-12)),.25,4.)
        np.testing.assert_allclose(weight,raw/(2*raw.sum()),rtol=1.e-12)
        diagnostics[key] = dict(effective_wells=.25/(weight@weight),
            effective_before=.25/(w[:n][index]@w[:n][index]),
            membership_quantiles=np.quantile(p,[.05,.5,.95]).tolist(),
            lower_clip=int((p<1/17).sum()),upper_clip=int((p>16/17).sum()))
    return adjusted,probability,diagnostics


def quartiles(raw):
    mid = raw[:,0]
    return mid-nn.functional.softplus(raw[:,1]),mid,mid+nn.functional.softplus(raw[:,2])


def pinball(r,tau):
    return torch.maximum(tau*r,(tau-1.)*r).mean()


def train(x,y,w,q,auxiliary,seed,*,steps=1800,tail=600,every=20,batch=512):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(nn.Linear(88,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),
                          nn.Linear(64,48),nn.SiLU(),nn.Linear(48,3))
    opt = torch.optim.AdamW(model.parameters(),lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
    a,b,u = (torch.as_tensor(z,dtype=torch.float32) for z in (x,y,q))
    issued = []
    for step in range(1,steps+1):
        ids = rng.choice(len(y),batch,p=w)
        low,mid,high = quartiles(model(a[ids]))
        loss = nn.functional.smooth_l1_loss(mid,b[ids],beta=.1)
        if auxiliary:
            loss = loss+.35*(pinball(b[ids]-low,.25)+pinball(b[ids]-high,.75))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step>steps-tail and step%every==0:
            with torch.no_grad():
                issued.append(model(u)[:,0].numpy())
    return np.mean(issued,axis=0,dtype=np.float64)


def combine(a,b,u,m,single,flat,anchor):
    matched = np.where(single,a,b)
    reverse = np.where(single,b,a)
    def blend(v):
        return .65*v+.2*flat+.15*anchor
    return np.column_stack([a,b,matched,u,reverse,m,blend(u),blend(reverse),blend(m),blend(matched)])


def unique(bank):
    # A full-vector duplicate must also match a small fixed subset.
    small = bank[:16]
    for j in range(bank.shape[1]-1):
        gap = np.abs((small[:,[j]]+small[:,j:-1])/2-small[:,[-1]]).max(axis=0)
        for k in np.flatnonzero(gap<1.e-10)+j:
            if np.max(np.abs((bank[:,j]+bank[:,k])/2-bank[:,-1]))<1.e-10:
                raise ValueError('Duplicate nominee')


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/repeat_systems_growth_transport_plan.md'))==PLAN
    banks = prior.load(PARENT)
    dev = [base.packet(s,'development') for s in banks]
    held = [base.packet(s,'held') for s in banks]
    for (r,*_),(q,*_),(old,_,_) in zip(dev,held,banks.values(),strict=True):
        base.separate(r,q)
        assert not set(r.center)&set(q.center)
        pd.testing.assert_frame_equal(old,q)
    assert not set(held[0][0].pair)&set(held[1][0].pair)
    r,features,v,weights = zip(*dev,*held)
    n = len(v[0])+len(v[1])
    rows = pd.concat(r,ignore_index=True)
    y,start = np.concatenate(v[:2]),np.concatenate(v[2:])
    single = rows.iloc[n:].groupby(['site','pair']).line.transform('nunique').to_numpy()==1
    x,w = np.vstack(features),np.concatenate(weights)
    lo,mid,hi = np.quantile(x[:n],[.25,.5,.75],axis=0)
    x = np.arcsinh((x-mid)/np.maximum(1.,hi-lo))
    sparse,ps,ds = transfer(x,rows,w,n,single)
    dense,pd_multi,dd = transfer(x,rows,w,n,~single)
    print(ds,dd,flush=True)
    dest = OUT/'issued'
    dest.mkdir()
    np.savez(dest/'training.npz',ids=rows.center.to_numpy()[:n],site=rows.site.to_numpy(str)[:n],
             folds=folds(rows.pair),sparse=sparse,dense=dense,uniform=w[:n],ps=ps,pd_multi=pd_multi,
             single=single)
    def average(label,mass,aux=True):
        predictions = []
        for seed in range(8800,8804):
            predictions.append(train(x[:n],y,mass,x[n:],aux,seed))
            print(label,seed,flush=True)
        return start+10*np.mean(predictions,axis=0)
    a = average('sparse',sparse)
    b = average('dense',dense)
    u = average('uniform',w[:n])
    m = np.where(single,average('sparse_median',sparse,False),average('dense_median',dense,False))
    def old(name):
        return np.concatenate([p[:,labels.index(name)] for _,labels,p in banks.values()])
    pred = combine(a,b,u,m,single,old('disconnected'),old('anchor'))
    assert pred.shape==(len(start),len(NAMES)) and np.isfinite(pred).all()
    files = {'training.npz':base.digest(dest/'training.npz')}
    for (site,(roster,_,p)),block in zip(banks.items(),np.split(pred,[len(r[2])]),strict=True):
        unique(np.column_stack([p,block]))
        name = site+'.npz'
        np.savez(dest/name,ids=roster.center.to_numpy(),names=NAMES,values=block)
        files[name] = base.digest(dest/name)
    receipt = dict(study=880,plan=PLAN,code=base.digest(Path(__file__)),parent=PARENT,files=files,
                   sparse=ds,dense=dd,torch=torch.__version__,sklearn=sklearn.__version__,
                   numpy=np.__version__)
    (dest/'issued.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest/'issued.json'))


if __name__=='__main__':
    issue()
