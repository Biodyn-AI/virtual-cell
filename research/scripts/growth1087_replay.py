"""Recheck purges and reconstruct original and conditional source-trained forecasts."""
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch
from scripts import growth1087_conditional as g
from scripts.growth1087_conditional import fit
from scripts import systems_growth_recovery_verify as v

PIN = '27760006740d8d78d448ba0c8a7e2b0410c6985fbf9326db897d48215dd99526'


def optimality(p,y,w,a):
    # Simplex optimality gap, the largest gain in any feasible first-order direction.
    r = p@a-y
    gradient = p.T@(w*r/np.hypot(r,.25))+.04*a
    return float(a@gradient-gradient.min())


def features(x):
    first,second = x.reshape(-1,2,3).transpose(1,0,2)
    order = np.lexsort((np.c_[first[:,2],second[:,2]],np.c_[first[:,0],second[:,0]],
                        np.c_[first[:,1],second[:,1]]))[:,0]
    z = np.where(order[:,None]==0,x,np.roll(x,3,axis=1))
    low = np.minimum(first[:,1],second[:,1])
    mid = np.where(low<0,low,np.prod(np.minimum(100.,z[:,[1,4]]),1)/100.)
    return np.column_stack([np.arcsinh((100.-z)/25.).clip(-4,4),mid,low])


def layers(inputs,path,depth):
    with np.load(path) as f:
        x = torch.tensor(inputs,dtype=torch.float32)
        for i in range(0,depth+1,2):
            x = torch.nn.functional.linear(x,torch.tensor(f[f'{i}.weight']),torch.tensor(f[f'{i}.bias']))
            if i<depth:
                x = torch.nn.functional.silu(x)
        return x


def base_fold(folder,k,x,y,q):
    methods = []
    for ordinal in (1,0):
        passes = []
        for seed in [1087+k,2087+k]:
            z = layers(q[:,:6],folder/f'net{seed}_{ordinal}.npz',4)
            if ordinal:
                prob = z.softmax(1)
                cdf = prob.cumsum(1)
                ix = torch.searchsorted(cdf,torch.full((len(q),1),.5)).flatten()
                m = (cdf[range(len(q)),ix]-.5)/prob[range(len(q)),ix]
                yhat = 2.5*(ix+.5-m)-100.
            else:
                yhat = torch.tensor(q[:,6],dtype=torch.float32)+100.*torch.tanh(z[:,0])
            passes.append(yhat.clamp(-100,200).numpy())
        methods.append(np.mean(passes,0,dtype=float))
    for j in (0,1):
        # Only load locally trained estimators covered by the pinned issuance inventory.
        with (folder/f'tree{k}_{j}.pkl').open('rb') as f:
            model = pickle.load(f)
        methods.append((model.predict(q)+j*q[:,6]).clip(-100,200))
    tree = cKDTree(x[:,:6])
    values = []
    for i in range(0,len(q),3072):
        ix = tree.query(q[i:i+3072,:6],k=64)[1]
        values.append(np.sort(y[ix],axis=1)[:,31:33].mean(1))
    return np.column_stack([*methods,np.concatenate(values).clip(-100,200)])


def conditional(folder,x,p,w):
    start = p@w
    columns = np.column_stack([x[:,:6],((np.c_[x[:,6:],start]-75.)/50.).clip(-4,4),
                               ((p-start[:,None])*.1).clip(-4,4)])
    forecasts = []
    for seed in g.SEEDS:
        z = layers(columns,folder/f'weights{seed}.npz',2).numpy().astype(float)
        mass = (.9*w+.02)*np.exp(z[:,:5])
        mixed = (mass*p).sum(1)/mass.sum(1)
        change = np.tanh(z[:,5])*10.
        final = np.clip(mixed+change,-100,200)
        forecasts.append(np.column_stack([mixed,start+change,(start+final)/2,final]).clip(-100,200))
    return np.mean(forecasts,0)


def verify(root):
    torch.set_num_threads(1)
    for folder,pin,stage in [(root,g.PIN,'issue'),(root/'conditional',PIN,'conditional')]:
        proof = json.loads(fit.checked(folder/'issued.json',pin).read_text())
        fit.lock(root,stage,proof['lock'])
        for name,h in proof['files'].items():
            fit.checked(folder/name,h)
    held = pd.concat([pd.read_csv(v.original('nci_unmeasured_issued',f'held/{s}_roster.csv.gz')) for s in ('FF','FG')])
    tables = [pd.read_pickle(v.original('nci_unmeasured_issued',s+'_masked.pkl')) for s in ('FF','FG')]
    raw = pd.concat(tables,ignore_index=True)
    ineligible = raw.loc[raw.pair.isin(held.pair)|raw.newplate,fit.PLATE]
    train = raw[~pd.MultiIndex.from_frame(raw[fit.PLATE]).isin(pd.MultiIndex.from_frame(ineligible))]
    q = raw.set_index('center',drop=False)
    assert q.index.is_unique
    q = q.loc[held.center]
    assert set(train.pair).isdisjoint(q.pair) and q.response.isna().all()
    assert set(train[fit.grid.WELLS].to_numpy().ravel()).isdisjoint(q[fit.grid.WELLS].to_numpy().ravel())
    with np.load(root/'predictions.npz') as f:
        np.testing.assert_array_equal(f['development'],train.center)
        np.testing.assert_array_equal(f['ids'],held.center)
        folds,w,valid,original = f['folds'],f['weights'],f['oof'],f['values']
    x,z = [features(r[fit.SINGLES].to_numpy(dtype=float)) for r in (train,q)]
    y = train.response.to_numpy(float)
    frames,checks = [],[]
    for k in range(3):
        a,b = folds!=k,folds==k
        assert set(train.pair[a]).isdisjoint(train.pair[b])
        assert set(train[fit.grid.WELLS].to_numpy()[a].ravel()).isdisjoint(train[fit.grid.WELLS].to_numpy()[b].ravel())
        assert not pd.MultiIndex.from_frame(train.loc[a,fit.PLATE]).isin(pd.MultiIndex.from_frame(train.loc[b,fit.PLATE])).any()
        rebuilt = base_fold(root/'models',k,x[a],y[a],np.vstack([x[b],z]))
        with np.load(root/'models'/f'fold{k}.npz') as f:
            np.testing.assert_array_equal(f['ids'],train.center[b])
            np.testing.assert_array_equal(f['predictions'][:-len(q)],valid[b])
            checks.append(float(abs(rebuilt-f['predictions']).max()))
            frames.append(f['predictions'][-len(q):])
        print(k,checks[-1],flush=True)
    assert max(checks)<1.e-4
    _,indices,size = np.unique(train.pair,return_inverse=True,return_counts=True)
    wt = .5/size[indices]/np.where(train.site=='FF',2031.,2062.)
    gaps = [optimality(valid[:,i:],y,wt,w[i,i:]) for i in (0,1)]
    assert max(gaps)<2.e-5 and (w>=0).all() and w[1,0]==0.
    v.near(w.sum(1),[1.,1.])
    p = sum(frames)/3.
    predicted = np.column_stack([p,p@w[1],p.sum(1)/5.,z[:,6:],p@w[0]])
    main = v.near(predicted,original)
    estimates = np.mean([conditional(root/'conditional',z,r,w[0]) for r in frames],0)
    with np.load(root/'conditional/predictions.npz') as f:
        np.testing.assert_array_equal(f['ids'],held.center)
        error = float(abs(f['values']-estimates).max())
        assert error<1.e-4,error
    fit.write(root/'replay.json',dict(study=1087,issued=g.PIN,additional=PIN,fold_gap=checks,stack_gap=main,
               conditional_gap=error,stationarity=gaps,source_rows=len(train),queries=len(held),pair_overlap=0,
               plate_overlap=0,well_overlap=0))


if __name__=='__main__':
    verify(Path(sys.argv[1]))
