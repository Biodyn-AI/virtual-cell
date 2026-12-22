"""1087. Purge entire plates, learn bounded six-input forecasts and cross-fit aggregation."""
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
from torch import nn
from scripts import systems_growth_recovery as base
from scripts.growth1078_source import write,digest
from scripts.growth1078_train import checked
from scripts.growth1046 import SINGLES,grid

NAMES = ['ordinal','direct','boost','residual','neighbors','without_ordinal','mean',
         'independent','minimum','stack']
PLATE = ['site','experiment','plate']
PLAN = Path('docs/growth1087_plan.md')


def lock(root,stage,pin):
    if not __debug__:
        raise ValueError('Assertions required')
    for line in checked(root/(stage+'.sha256'),pin).read_text().splitlines():
        h,name = line.split('  ')
        checked(Path(name),h)
        checked(root/'repo'/name,h)


def include(frame,pairs):
    return ~(frame.pair.isin(pairs)|frame.newplate.astype(bool)).groupby(
        [frame[k] for k in PLATE]).transform('max')


def partition(frame):
    p = frame.groupby('pair').ngroup().to_numpy()
    a = frame.groupby(PLATE).ngroup().to_numpy()
    incidence = sparse.csr_matrix((np.ones(len(frame)),(p,a)))
    count,labels = sparse.csgraph.connected_components(incidence@incidence.T)
    group = labels[p]
    size = np.bincount(group)
    site = frame.site.groupby(group).first()
    assert frame.site.groupby(group).nunique().max()==1
    load = {k:np.zeros(3,int) for k in site.unique()}
    assignment = np.zeros(count,int)
    for k in np.argsort(-size,kind='stable'):
        mass = load[site[k]]
        assignment[k] = mass.argmin()
        mass[assignment[k]] += size[k]
    return assignment[group],group


def read():
    source = base.release('nci_unmeasured_issued',base.ROSTER,manifest='release.sha256')
    query = pd.concat([base.roster(k,'held') for k in base.SIZES])
    targets = set(query.pair)
    assert len(targets)==794
    train,held,details = [],[],{}
    for site in base.SIZES:
        raw = pd.read_pickle(source(site+'_masked.pkl'))
        assert raw.loc[raw.newplate,'response'].isna().all()
        test = raw.set_index('center',drop=False).loc[query.center[query.site==site]]
        h = raw.loc[include(raw,targets)]
        assert test.newplate.all() and h.response.notna().all()
        assert targets.isdisjoint(h.pair) and not np.intersect1d(h[grid.WELLS],test[grid.WELLS]).size
        base.separate(h,test)
        details[site] = dict(retained=len(h),excluded=int((~raw.newplate).sum()-len(h)),
                             pairs=h.pair.nunique(),plates=h.groupby(PLATE).ngroups)
        keep = PLATE+['pair','center','response']+SINGLES
        train.append(h[keep])
        held.append(test[keep])
    return pd.concat(train,ignore_index=True),pd.concat(held,ignore_index=True),details


def features(x):
    a,b = x[:,:3],x[:,3:]
    swap = (a[:,1]>b[:,1])|((a[:,1]==b[:,1])&((a[:,0]>b[:,0])|((a[:,0]==b[:,0])&(a[:,2]>b[:,2]))))
    raw = np.where(swap[:,None],x[:,[3,4,5,0,1,2]],x)
    low = raw[:,1]
    expected = np.where(low<0,low,low.clip(max=100)*raw[:,4].clip(max=100)/100.)
    return np.column_stack([np.arcsinh((100.-raw)/25.).clip(-4,4),expected,low])


def target(y):
    return (1.+torch.arange(120)[None,:]-(y[:,None]+100.)/2.5).clamp(0,1)


def median(p):
    cdf = p.cumsum(1)
    i = (cdf<.5).sum(1).clamp(max=120)
    row = torch.arange(len(i))
    frac = 1.+(.5-cdf[row,i])/p[row,i].clamp_min(1.e-12)
    return (-100.+2.5*(i+frac-.5)).clamp(-100.,200.).numpy()


def balance(frame):
    return 1./frame.site.nunique()/frame.groupby('site').pair.transform('nunique').to_numpy()/(
        frame.groupby(['site','pair']).pair.transform('size').to_numpy())


def stack(p,y,w):
    def objective(a):
        err = p@a-y
        r = np.sqrt(err*err+.25**2)
        return w@r+.02*(a@a),p.T@(w*err/r)+.04*a
    n = p.shape[1]
    fit = minimize(objective,np.ones(n)/n,jac=True,bounds=[(0.,1.)]*n,method='SLSQP',
                   constraints=dict(type='eq',fun=lambda a:a.sum()-1.,jac=lambda a:np.ones_like(a)),
                   options=dict(ftol=1.e-12,maxiter=150))
    assert fit.success,fit.message
    return fit.x


def neural(x,y,w,q,k,ordinal,root):
    a,b = [torch.as_tensor(z,dtype=torch.float32) for z in (x,q)]
    obs = torch.tensor(y,dtype=torch.float32)
    forecasts = []
    for seed in (1087+k,2087+k):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = nn.Sequential(nn.Linear(6,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                              nn.Linear(64,121 if ordinal else 1))
        optim = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
        trace = []
        batches = rng.choice(len(a),size=(1200,384),p=w)
        for step,ids in enumerate(batches):
            if step==900:
                optim.param_groups[0]['lr'] = .0007
            z = model(a[ids,:6])
            if ordinal:
                loss = (z.softmax(1).cumsum(1)[:,:120]-target(obs[ids])).square().mean()
            else:
                pred = a[ids,6]+100.*torch.tanh(z[:,0])
                loss = nn.functional.smooth_l1_loss(pred,obs[ids],beta=2.)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            trace.append(loss.item())
        np.savez(root/f'net{seed}_{int(ordinal)}.npz',trace=trace,
                 **{j:v.numpy() for j,v in model.state_dict().items()})
        with torch.no_grad():
            z = model(b[:,:6])
            pred = median(z.softmax(1)) if ordinal else (b[:,6]+100.*torch.tanh(z[:,0])).clamp(-100,200).numpy()
            forecasts.append(pred)
    return np.mean(forecasts,0,dtype=float)


def learners(x,y,w,q,k,root):
    methods = []
    for mode in (True,False):
        methods.append(neural(x,y,w,q,k,mode,root))
    print('Fold',k,'networks ready',flush=True)
    for residual in (0,1):
        tree = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.08,max_iter=110,
                  max_leaf_nodes=31,min_samples_leaf=60,l2_regularization=1.,early_stopping=False,random_state=1087+k)
        tree.fit(x,y-residual*x[:,6],sample_weight=w*len(w))
        methods.append((tree.predict(q)+residual*q[:,6]).clip(-100.,200.))
        with (root/f'tree{k}_{residual}.pkl').open('xb') as f:
            pickle.dump(tree,f,protocol=5)
        print('Fold',k,'tree',residual,flush=True)
    index = cKDTree(x[:,:6])
    values = []
    for a in range(0,len(q),2048):
        ix = index.query(q[a:a+2048,:6],k=64,workers=1)[1]
        values.append(np.median(y[ix],axis=1))
    return np.column_stack([*methods,np.concatenate(values).clip(-100.,200.)])


def compose(p,inputs,weights):
    return np.column_stack([p,p[:,1:]@weights[1,1:],p.mean(1),inputs[:,6:],p@weights[0]])


def issue(root,pin):
    torch.set_num_threads(1)
    lock(root,'issue',pin)
    h,q,details = read()
    folds,groups = partition(h)
    assert len(h)==234656 and len(np.unique(groups))==172
    x,z = [features(r[SINGLES].to_numpy(dtype=float)) for r in (h,q)]
    y = h.response.to_numpy(float)
    folder = root/'models'
    folder.mkdir()
    out = np.zeros((len(x),5))
    held = []
    for k in range(3):
        a,b = h[folds!=k],h[folds==k]
        assert set(a.pair).isdisjoint(b.pair)
        assert not pd.MultiIndex.from_frame(a[PLATE]).isin(pd.MultiIndex.from_frame(b[PLATE])).any()
        print('Fold',k,len(a),len(b),flush=True)
        predictions = learners(x[a.index],y[a.index],balance(a),np.vstack([x[b.index],z]),k,folder)
        out[b.index] = predictions[:len(b)]
        held.append(predictions[len(b):])
        np.savez(folder/f'fold{k}.npz',ids=b.center.to_numpy(),predictions=predictions)
    w = balance(h)
    weights = np.vstack([stack(out,y,w),np.r_[0.,stack(out[:,1:],y,w)]])
    forecast = compose(np.mean(held,0),z,weights)
    assert forecast.shape==(15147,len(NAMES)) and np.isfinite(forecast).all()
    np.savez_compressed(root/'predictions.npz',ids=q.center.to_numpy(),values=forecast,weights=weights,
                        development=h.center.to_numpy(),groups=groups,folds=folds,oof=out)
    files = {str(f.relative_to(root)):digest(f) for f in [root/'predictions.npz',*sorted(folder.iterdir())]}
    write(root/'issued.json',dict(study=1087,plan=digest(PLAN),lock=pin,names=NAMES,roster=base.ROSTER,
             details=details,folds=np.bincount(folds).tolist(),weights=weights.tolist(),files=files))


if __name__=='__main__':
    issue(Path(sys.argv[1]),sys.argv[2])
