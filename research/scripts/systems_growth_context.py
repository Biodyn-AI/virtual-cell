"""885. Growth forecasts conditional on matched vehicle and time-zero signals."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
from torch import nn
from scripts import systems_growth_recovery as base
from scripts import systems_growth_transport as prior
from scripts import systems_growth_transport_test as last

OUT = base.ROOT/'analyses/2026-12-19-systems-growth-context'
PLAN = '16adedafb5031666b649ff936d071ee9ceaf5c5ccf5f6fcdf9099cc2ea80141e'
PARENT = 'b6f22ac9bd4ad6594e8483d6fbca5d4c71443012fd99590eb2862e30bbd6278c'
DICTIONARY = '89c5f9e49989a5dc68c3c0a4665b310fd749d7a7a5e3f69608e171865b2e7bda'
NAMES = ['on885','off885','direct885','levels885','tree885','blind_tree885',
         'tree_shift885','translated885','context885']


def project(path,meta):
    """Only parse identity, validity and the two named reference columns."""
    mapping = dict(SCREENER='site',STUDY='experiment',PLATE='plate',CELLNAME='line',
                   VALID='valid',NSC1='first',NSC2='second')
    controls = ['CONTROLVALUE','TZVALUE']
    ids = set(meta.index)
    assert meta.index.is_unique and meta.index.is_monotonic_increasing
    wanted = pd.read_csv(path,skiprows=lambda i:i>0 and i-1 not in ids,
                         usecols=[*mapping,*controls],dtype={k:str for k in mapping})
    for k,j in mapping.items():
        np.testing.assert_array_equal(wanted[k].fillna(''),meta[j].astype(object).fillna(''))
    return wanted[controls].set_axis(meta.index).astype(float)


def match(meta,ids):
    """Map two middle-dose roles and their eligible single-agent records to the same groups."""
    centers = meta.loc[ids]
    keys = ['site','experiment','line','first','lot1','a','au']
    second = ['site','experiment','line','second','lot2','b','bu']
    roles = pd.concat([centers[keys],centers[second].set_axis(keys,axis=1)],ignore_index=True)
    assert roles.notna().all().all() and len(set(ids))==len(ids)
    codes,index = pd.factorize(pd.MultiIndex.from_frame(roles))
    mono = meta.loc[meta.second.isna(),keys]
    group = index.get_indexer(pd.MultiIndex.from_frame(mono))
    valid = group>=0
    assert len(np.unique(group[valid]))==len(index)
    positions = np.r_[ids,mono.index[valid].to_numpy()]
    order = np.argsort(positions)
    return positions[order],codes[:len(ids)],codes[len(ids):],np.r_[codes[:len(ids)],group[valid]][order]


def references(rows):
    reader = base.release('nci_unmeasured_issued',base.ROSTER,manifest='release.sha256')
    meta = pd.read_pickle(reader('meta.pkl'))
    centers = rows.center.to_numpy()
    for col in ('site','line','experiment','plate','first','second'):
        np.testing.assert_array_equal(meta.loc[centers,col].astype(str),rows[col].astype(str))
    ids,a,b,groups = match(meta,centers)
    subset = meta.loc[ids]
    del meta
    assert (subset.valid=='Y').all() and (subset.second.notna()==subset.index.isin(centers)).all()
    raw = reader('original/source/ComboDrugGrowth_Nov2017.zip')
    z = project(raw,subset)
    mono = subset.second.isna().to_numpy()
    by_id = z[mono].groupby(groups[mono]).median()
    refs = np.stack([z.loc[centers],by_id.loc[a],by_id.loc[b]],axis=1)
    return refs,dict(raw=base.digest(raw),identifiers=base.digest(reader('meta.pkl')),
                     projected=len(ids),centers=len(centers),monotherapies=int(mono.sum()))


def signal(g,r):
    c,z = r.T
    return z + g*np.where(g>=0,c-z,z)/100


def percent(t,r):
    c,z = r.T
    return 100*(t-z)/np.where(t>=z,c-z,z)


def translate(g,source,target):
    return np.clip(percent(signal(g,source),target)-g,-60.,60.)


def features(refs,middle,start,ndev):
    r = refs.copy()
    bad = ~np.isfinite(r).all(2)|(r[:,:,1]<=0)|(r[:,:,0]<=r[:,:,1])
    for j in range(3):
        fill = np.median(r[:ndev,j][~bad[:ndev,j]],axis=0)
        r[bad[:,j],j] = fill
    target,a,b = r.transpose(1,0,2)
    source = np.sqrt(a*b)
    def levels(pair,j):
        c,z = pair.T
        return np.column_stack([np.log(c),np.log(z),np.log(c-z),z/c,bad[:,j]])
    def ordered(first,second):
        high = np.sign(middle[:,0]-middle[:,1])[:,None]
        avg,step = (first+second)/2,high*(first-second)/2
        return np.column_stack([avg+step,avg-step])
    level = levels(target,0)
    left,right = levels(a,1),levels(b,2)
    u,v = middle.T
    da,db = translate(u,a,target),translate(v,b,target)
    l,rgt = u+da,v+db
    def nci(x,y):
        return np.where(np.minimum(x,y)<0,np.minimum(x,y),np.minimum(x,100)*np.minimum(y,100)/100)
    ratio = (signal(u,a)/a[:,0])*(signal(v,b)/b[:,0])
    joint = np.column_stack([nci(l,rgt)-nci(u,v),np.minimum(l,rgt)-np.minimum(u,v),
                             translate(start,source,target),percent(ratio*target[:,0],target)-nci(u,v)])
    high_low = ordered(np.column_stack([left[:,:3]-level[:,:3],da]),
                       np.column_stack([right[:,:3]-level[:,:3],db]))
    x = np.column_stack([level,ordered(left,right),high_low,np.clip(joint,-60.,60.)])
    assert np.isfinite(x).all()
    n = np.arange(len(x))>=ndev
    matched = (target==a).all(1)&(target==b).all(1)&~bad.any(1)
    return x,np.stack([source,target],1),dict(missing=bad.sum(0).tolist(),
        invalid_held=bad[n].sum(0).tolist(),identical_held=int(matched[n].sum()),held=int(n.sum()))


def train(x,y,w,withhold,seed,*,steps=1800,tail=600,every=20,batch=512):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    masks = np.random.default_rng(seed+100)
    net = nn.Sequential(nn.Linear(x.shape[1],96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),
                        nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00005)
    a,b = torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(y,dtype=torch.float32)
    q = a[len(y):]
    blank = q.clone()
    blank[:,88:] = 0
    snapshots = []
    for step in range(1,steps+1):
        ids = rng.choice(len(y),batch,p=w)
        obs = a[ids]
        obs[masks.random(batch)<withhold,88:] = 0
        loss = nn.functional.smooth_l1_loss(net(obs)[:,0],b[ids],beta=.1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step>steps-tail and step%every==0:
            with torch.no_grad():
                snapshots.append(torch.stack([net(q)[:,0],net(blank)[:,0]]).numpy())
    return np.mean(snapshots,axis=0,dtype=np.float64)


def fit(x,y,w,start,anchor,refs):
    n = len(y)
    def mlp(k,prob):
        rows = np.column_stack([x[:,:k],np.ones(len(x))])
        choices = [train(rows,y,w,prob,seed) for seed in range(8850,8854)]
        print('Network',k,prob,flush=True)
        return start+10*np.mean(choices,axis=0)
    def tree(inputs):
        parts = []
        for seed,(steps,leaves) in enumerate([(110,15),(160,9)],8850):
            model = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
                max_iter=steps,max_leaf_nodes=leaves,min_samples_leaf=100,l2_regularization=2.,
                early_stopping=False,random_state=seed)
            model.fit(inputs[:n],y,sample_weight=n*w)
            parts.append(model.predict(inputs[n:]))
        print('Booster',inputs.shape[1],flush=True)
        return start+10*np.mean(parts,axis=0)
    on,off = mlp(x.shape[1],.35)
    direct,_ = mlp(x.shape[1],0.)
    levels,blank = mlp(103,.35)
    boost,basic = tree(x),tree(x[:,:88])
    def correct(a,b):
        return anchor+.75*(a-b)
    return np.column_stack([on,off,direct,correct(levels,blank),boost,basic,correct(boost,basic),
        anchor+translate(anchor,refs[:,0],refs[:,1]),correct(on,off)])


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(OUT/'ALMANAC_DataFields.txt')==DICTIONARY
    assert base.digest(Path('docs/repeat_systems_growth_context_plan.md'))==PLAN
    banks = last.load(PARENT)
    dev = [base.packet(s,'development') for s in banks]
    held = [base.packet(s,'held') for s in banks]
    frames,raw,v,weights = zip(*dev,*held)
    rows = pd.concat(frames,ignore_index=True)
    n = len(v[0])+len(v[1])
    y,start = np.concatenate(v[:2]),np.concatenate(v[2:])
    w = np.concatenate(weights[:2])
    refs,report = references(rows)
    print(report,flush=True)
    root = base.release('nci_replicates_historical',base.FEATURE,'2026-12-17-nci-replicates/')
    table = np.empty((len(rows),27))
    pair = np.empty((len(start),2,2))
    for j,(s,(q,_,_)) in enumerate(banks.items()):
        base.separate(frames[j],frames[j+2])
        pd.testing.assert_frame_equal(q,frames[j+2])
        mask = (rows.site==s).to_numpy()
        with np.load(root(s+'_development.npz')) as d,np.load(root(s+'_held.npz')) as h:
            middle = np.vstack([d['middle'],h['middle']])
        features0 = np.vstack([raw[j],raw[j+2]])
        np.testing.assert_array_equal(np.sort(middle,axis=1)[:,::-1],features0[:,-2:])
        block,r,report[s] = features(refs[mask],middle,features0[:,84],len(frames[j]))
        table[mask] = block
        pair[mask[n:]] = r[len(frames[j]):]
    print(report,flush=True)
    def standardize(m,floor):
        lo,mid,hi = np.quantile(m[:n],[.25,.5,.75],axis=0)
        return np.arcsinh((m-mid)/np.maximum(floor,hi-lo))
    x = np.column_stack([standardize(np.vstack(raw),1.),standardize(table,.01)])
    anchor = np.concatenate([.5*(p[:,labels.index('recovery')]+p[:,labels.index('uniform_blend880')])
                             for _,labels,p in banks.values()])
    pred = fit(x,y,w,start,anchor,pair)
    assert pred.shape==(15147,len(NAMES)) and np.isfinite(pred).all()
    output = OUT/'issued'
    output.mkdir()
    np.savez(output/'controls.npz',ids=rows.center.to_numpy(),refs=refs,features=table)
    files = {'controls.npz':base.digest(output/'controls.npz')}
    for (s,(q,_,old)),new in zip(banks.items(),np.split(pred,[len(held[0][0])]),strict=True):
        prior.unique(np.column_stack([old,new]))
        name = s+'.npz'
        np.savez(output/name,ids=q.center.to_numpy(),names=NAMES,values=new)
        files[name] = base.digest(output/name)
    receipt = dict(study=885,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   dictionary=DICTIONARY,diagnostics=report)
    dest = output/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest))


if __name__=='__main__':
    issue()
