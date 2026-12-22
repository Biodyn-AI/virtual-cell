"""Reconstruct source pair probabilities independently, then replay all network outputs."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scripts import growth1087_replay as old
from scripts import growth1101 as fit

ISSUED = 'e60c27c7551af9e66620c64bb34c07d3300e22a53a3a08e3effd55ed043dd4f4'


def recompute(frame,fold):
    random = np.random.default_rng(1101+fold)
    weights = np.zeros((len(frame),5))
    group = np.zeros(len(frame),int)
    for site in sorted(frame.site.unique()):
        rows = np.flatnonzero(frame.site.to_numpy()==site)
        _,ix,n = np.unique(frame.pair.to_numpy()[rows],return_inverse=True,return_counts=True)
        strata = np.where(n==1,0,np.where(n<20,1,2))
        random_group = random.permutation(strata)
        group[rows] = strata[ix]
        sizes = np.array([sum(strata==j) for j in range(3)])
        P = np.ones(len(n))/len(n)
        S,R = [1./sizes[k]/3 for k in (strata,random_group)]
        root = np.sqrt(1./n)
        mass = np.column_stack([S,(3*P+S)/4,(P+R)/2,root/root.sum(),(P+S)/2])
        weights[rows] = mass[ix]/n[ix,None]*.5
    return weights,group


def risk(pair,y,estimates,names):
    err = pd.DataFrame(abs(estimates-y[:,None]),columns=names).groupby(np.asarray(pair))
    n = err.size()
    cost = err.mean()
    masks = dict(all=n>0,one=n==1,small=(n>1)&(n<20),large=n>=20)
    return {key:cost[mask].mean().to_dict() if mask.any() else None for key,mask in masks.items()}


def forward(folder,x,k):
    outputs = []
    for arm in fit.FITS:
        predictions = []
        for seed in (1087+k,2087+k):
            z = old.layers(x[:,:6],folder/arm/f'net{seed}_0.npz',4)
            base = torch.tensor(x[:,6],dtype=torch.float32)
            estimate = torch.clamp(base+100.*torch.tanh(z[:,0]),-100.,200.)
            predictions.append(estimate.numpy())
        outputs.append(np.mean(predictions,0,dtype=float))
    return np.column_stack(outputs)


def run(root):
    torch.set_num_threads(1)
    proof = json.loads(fit.checked(root/'issued.json',ISSUED).read_text())
    fit.lock(root,'issue',proof['lock'])
    for name,pin in proof['files'].items():
        fit.checked(root/name,pin)
    h,q,folds,dev,direct = fit.inputs()
    assert set(h.pair).isdisjoint(q.pair)
    x,z = [old.features(r[fit.original.SINGLES].to_numpy(dtype=float)) for r in (h,q)]
    validation = np.empty((len(h),5))
    estimates,checks = [],[]
    for k in range(3):
        a,b = folds!=k,folds==k
        assert set(h.pair[a]).isdisjoint(h.pair[b])
        assert not pd.MultiIndex.from_frame(h.loc[a,fit.original.PLATE]).isin(
            pd.MultiIndex.from_frame(h.loc[b,fit.original.PLATE])).any()
        weights,group = recompute(h[a],k)
        pred = forward(root/'models',np.vstack([x[b],z]),k)
        with np.load(root/'models'/f'fold{k}.npz') as f:
            np.testing.assert_array_equal(group,f['group'])
            gap = float(abs(pred-f['forecast']).max())
            diff = float(abs(weights-f['weights']).max())
            assert diff<1.e-14 and gap<1.e-4
        by_pair = pd.DataFrame(weights).groupby(h.pair[a].to_numpy()).sum().to_numpy()
        size = 1./(by_pair**2).sum(0)
        np.testing.assert_allclose(size,proof['stats'][k]['effective_pairs'],rtol=1.e-10)
        checks.append(dict(fold=k,prediction=gap,weights=diff))
        validation[b] = pred[:-len(q)]
        estimates.append(pred[-len(q):])
    def complete(p,base):
        return np.insert(p,4,(base+p[:,0])/2,axis=1)
    source = complete(validation,dev)
    target = complete(sum(estimates)/3.,direct)
    with np.load(root/'predictions.npz') as f:
        np.testing.assert_array_equal(f['ids'],q.center)
        np.testing.assert_array_equal(f['development'],h.center)
        np.testing.assert_allclose(source,f['oof'],atol=1.e-4,rtol=0.)
        np.testing.assert_allclose(target,f['values'],atol=1.e-4,rtol=0.)
    reports = {}
    labels = ['direct',*fit.NAMES]
    for site in fit.original.base.SIZES:
        train,held = h.site.eq(site),q.site.eq(site)
        p = np.column_stack([direct,target])[held]
        reports[site] = dict(source=risk(h.pair[train],h.response.to_numpy()[train],
                               np.column_stack([dev,source])[train],labels),
                               receiving_ranges=dict(zip(labels,np.c_[p.min(0),p.max(0)].tolist(),strict=True)))
    fit.write(root/'replay.json',dict(study=1101,issued=ISSUED,checks=checks,reports=reports))


if __name__=='__main__':
    run(Path(sys.argv[1]))
