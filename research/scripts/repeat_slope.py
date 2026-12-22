"""Development only. Test a depth slope trained on family 211 and evaluated on 212."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_sparse_calibration import columns, correct, forecasts, networks
from scripts.repeat_sparse_evaluate import historical
from scripts.repeat_sparse_keys import TARGETS
from scripts.repeat_surface_fusion import project
from scripts.repeat_surface_score import GRID, WIDTHS


FIT_SHA = '1d3da266ade23ac23b7ee900413e8c9420eb14bdb1b3b4535cbb9d1c5506f265'
MANIFESTS = {
    'population':('13e653d30bfec08f96524c3c8f24e97ae1a3c613438342add5ff9bafb7d1fb86',
                  '7bdd42d60f66949387377283c6f43c986fbce025e696997370de7be1c6c37475'),
    'antibody':('795c643a899d8d36a82d5191c59f57e3297c6db366fa8c0fc7c71788513c7f2f',
                '02157057c8130076ff5a3a857188b5e52978b4f023a4f6a36ec0871f1d7b985a')}
SITES = {'population':{'Newcastle':54,'MGB':92},'antibody':{'Chongqing':40,'HCC':15}}
METHODS = ('unchanged','raw','global','shrunk')


def checked(path,digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError(f'Changed archive member {path.name}')
    return raw


def packets(folder,stage):
    hashes = {}
    for name,digest in zip(('inputs','scored'),MANIFESTS[stage],strict=True):
        manifest = checked(folder/(name+'.sha256'),digest)
        for line in manifest.decode().splitlines():
            sha,key = line.split('  ',1)
            hashes[key] = sha
    for site,n in SITES[stage].items():
        name = site+'.json'
        donors = json.loads(checked(folder/name,hashes[name]))['donors']
        keys = sorted(k for k in donors if site!='HCC' or donors[k]['trial'] is True)
        if len(keys)!=n:
            raise ValueError('Historical selection changed')
        for k in keys:
            paths = [f'{kind}/{k}.npz' for kind in ('calibration','outcomes')]
            for filename in paths:
                checked(folder/filename,hashes[filename])
            with np.load(folder/paths[0]) as ref,np.load(folder/paths[1]) as truth:
                np.testing.assert_array_equal(ref['ids'],truth['ids'])
                if len(set(ref['ids'])|set(ref['reference_ids']))!=896:
                    raise ValueError('Overlapping query and calibration')
                yield site,k,historical(ref),truth['y'][:,:6]


def depth(x,query):
    """Project onto a common log-count shift using the seven measured antibodies."""
    a,b = np.log1p(x.astype(float)),np.log1p(query.astype(float))
    center = np.median(a,axis=0)
    d,q = np.median(a-center,axis=1),np.median(b-center,axis=1)
    scale = max(d.std(),.10)
    return (d-d.mean())/scale,(q.clip(d.min(),d.max())-d.mean())/scale


def coefficients(d,errors):
    """Integrate observed-minus-predicted CDFs and omit one held block at a time."""
    residual = errors@WIDTHS
    def slope(use):
        z = d[use]-d[use].mean()
        return (z@residual[use])/max(float(z@z),1.e-10)
    block = np.arange(128)//16
    deleted = [slope(block!=i) for i in range(8)]
    return slope(slice(None)),7*np.var(deleted,axis=0)


def forecast(state,sample):
    models,weights = state
    field,ref,errors = forecasts(models,sample)
    base,terms = columns(field,sample,ref,errors)
    baseline = correct(base,terms,weights).astype(float)
    d,q = depth(sample['x'],sample['query'])
    beta,var = coefficients(d,errors)
    spread = baseline*(1-baseline)
    location = spread/np.maximum((spread@WIDTHS)[...,None],.10)
    return baseline,location*(q[:,None]*beta)[...,None],beta,var,q


def moments(state,sample,y):
    base,delta,beta,var,_ = forecast(state,sample)
    residual = (y[...,None]<=GRID[:-1])-base
    return np.stack((beta,var,((delta*residual)@WIDTHS).mean(0),
                     ((delta*delta)@WIDTHS).mean(0)))


def reliability(prior,var):
    prior = np.asarray(prior)
    return np.divide(prior,prior+var,out=np.zeros_like(var,dtype=float),where=prior+var>0)


def fit(groups):
    """Fit the prior and both global steps once, weighting the two sites equally."""
    if set(groups)!=set(SITES['population']):
        raise ValueError('Use only the two family 211 sites')
    a,b = (np.asarray(groups[key]) for key in SITES['population'])
    beta,var,xy,xx = np.concatenate((a,b)).transpose(1,0,2)
    weight = np.r_[np.full(len(a),.5/len(a)),np.full(len(b),.5/len(b))]
    prior = np.maximum(0,weight@(beta*beta-var))
    def step(gate):
        numerator = (weight@(gate*xy)).sum()
        denominator = (weight@(gate*gate*xx)).sum()
        return float(np.clip(numerator/max(denominator,1.e-15),0,1))
    return dict(prior=prior.tolist(),global_step=step(1.),shrunk_step=step(reliability(prior,var)))


def diagnosis(groups):
    """Expose the uncensored moments, including a possible negative fitted step."""
    square,var,xy,xx = np.mean([[np.mean(rows[:,0]**2,axis=0),*rows[:,1:].mean(0)]
                                for rows in groups.values()],axis=0)
    return dict(markers=list(TARGETS),slope_second_moment=square.tolist(),
                jackknife_variance=var.tolist(),unconstrained_step=float(xy.sum()/xx.sum()))


def variants(base,delta,var,spec):
    gated = reliability(spec['prior'],var)*spec['shrunk_step']
    return dict(zip(METHODS,(base,project(base+delta),project(base+spec['global_step']*delta),
                             project(base+gated[None,:,None]*delta)),strict=True))


def components(cdf,y,q):
    """Split error into donor, between-depth-group and within-group terms per marker."""
    error = cdf-(y[...,None]<=GRID[:-1]).astype(float)
    mean = error.mean(0)
    donor = mean**2@WIDTHS
    group = np.searchsorted(np.quantile(q,np.arange(1,8)/8),q,side='right')
    between = np.zeros(6)
    for k in np.unique(group):
        subset = error[group==k]
        between += ((subset.mean(0)-mean)**2@WIDTHS)*(len(subset)/len(q))
    total = (error**2@WIDTHS).mean(0)
    return np.stack((donor,between,total-donor-between))


def partitions(sample,y):
    """Three disjoint 128-cell reference sets, each predicting the same last 512 cells."""
    x = np.vstack((sample['x'],sample['query']))
    targets = np.vstack((sample['y'],y))
    for start in range(0,384,128):
        ref = slice(start,start+128)
        yield dict(x=x[ref],y=targets[ref],query=x[384:]),targets[384:]


def contrast(new,old,counts):
    delta = old-new
    gains = counts@delta/len(old)
    ratios = 100*gains/(counts@old/len(old))
    return dict(gain=float(delta.mean()),percent=float(100*delta.mean()/old.mean()),
                interval97_5=np.quantile(gains,[.0125,.9875]).tolist(),
                percent_interval97_5=np.quantile(ratios,[.0125,.9875]).tolist(),
                improved=int((delta>0).sum()))


def summary(parts,counts):
    # participant by variant by decomposition term by marker
    scores = parts.sum(2).mean(-1)
    estimates = dict(zip(METHODS,scores.T,strict=True))
    comparisons = {k:contrast(v,scores[:,0],counts) for k,v in estimates.items() if k!='unchanged'}
    comparisons['shrunk_vs_global'] = contrast(scores[:,3],scores[:,2],counts)
    diff = (parts[:,0]-parts[:,3]).mean(0)
    raw = (parts[:,0]-parts[:,1]).mean(0)
    return dict(loss={k:float(v.mean()) for k,v in estimates.items()},contrasts=comparisons,
                gain_components=dict(zip(('donor','between','within'),diff.mean(1).tolist(),strict=True)),
                gain_per_marker=dict(zip(TARGETS,diff.sum(0).tolist(),strict=True)),
                raw_gain_components=dict(zip(('donor','between','within'),raw.mean(1).tolist(),strict=True)),
                raw_gain_per_marker=dict(zip(TARGETS,raw.sum(0).tolist(),strict=True)))


def evaluate(state,spec,sample,y):
    def one(packet,outcome):
        base,delta,_,var,q = forecast(state,packet)
        field = variants(base,delta,var,spec)
        parts = np.array([components(v,outcome,q) for v in field.values()])
        return parts,np.stack(list(field.values()))
    main,_ = one(sample,y)
    splits,values = zip(*(one(packet,truth) for packet,truth in partitions(sample,y)),strict=True)
    spread = (np.var(values,axis=0)@WIDTHS).mean((1,2))
    return main,np.array(splits),spread


def run(prefix,dest):
    development = Path(str(prefix)+'-sparse-development')
    calibration = json.loads(checked(development/'historical/results/repeat_sparse_fit.json',FIT_SHA))
    models,hashes = networks(development,benchmarks=False)
    if hashes!={k:v for k,v in calibration['hashes'].items() if not k.endswith('_marker')}:
        raise ValueError('Unexpected sparse weights')
    state = models,calibration['deploy']
    groups = {k:[] for k in SITES['population']}
    for site,key,sample,y in packets(Path(str(prefix)+'-population'),'population'):
        groups[site].append(moments(state,sample,y))
        if len(groups[site])%10==0:
            print(site,len(groups[site]),'training',flush=True)
    spec = fit(groups)
    np.savez_compressed(dest/'moments.npz',**groups)
    (dest/'coefficients.json').write_text(json.dumps(spec,indent=2)+'\n')
    print('Fit on family 211 only',spec,flush=True)
    studies = {k:[] for k in SITES['antibody']}
    for site,key,sample,y in packets(Path(str(prefix)+'-antibody'),'antibody'):
        studies[site].append((key,*evaluate(state,spec,sample,y)))
        print(site,len(studies[site]),'evaluated',flush=True)
    for site,participants in studies.items():
        keys,parts,splits,spread = map(np.asarray,zip(*participants,strict=True))
        np.savez_compressed(dest/(site+'.npz'),keys=keys,parts=parts,splits=splits,spread=spread)
    summarize(dest)


def summarize(dest):
    with np.load(dest/'moments.npz') as archive:
        groups = dict(archive)
    spec = fit(groups)
    if spec!=json.loads((dest/'coefficients.json').read_text()):
        raise ValueError('Different stored fit')
    report = dict(development_only=True,base_fit_sha256=FIT_SHA,training=SITES['population'],
                  coefficients=spec,diagnosis=diagnosis(groups),seed=713,draws=65536,sites={})
    for site,n in SITES['antibody'].items():
        with np.load(dest/(site+'.npz')) as archive:
            parts,splits,spread = (archive[k] for k in ('parts','splits','spread'))
            if len(set(archive['keys']))!=n or parts.shape!=(n,4,3,6) or splits.shape!=(n,3,4,3,6):
                raise ValueError('Incomplete evaluation')
        counts = np.random.default_rng(713).multinomial(n,np.full(n,1/n),65536)
        repeated = summary(splits.mean(1),counts)
        repeated['reference_variance'] = dict(zip(METHODS,spread.mean(0).tolist(),strict=True))
        repeated['variance_contrast'] = contrast(spread[:,3],spread[:,0],counts)
        repeated['raw_variance_contrast'] = contrast(spread[:,1],spread[:,0],counts)
        report['sites'][site] = dict(donors=n,primary=summary(parts,counts),reference_sensitivity=repeated)
    (dest/'repeat_slope.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix',type=Path,help='Path ending in 2026-12-14-panel')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    directory = Path(str(args.prefix)+'-slopes')
    directory.mkdir(exist_ok=True)
    run(args.prefix,directory)
