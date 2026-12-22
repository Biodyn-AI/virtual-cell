"""1074. Require the same RNA competitor across both programs for each resample."""
from collections import Counter
import gzip
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from scripts.early1050_issue import BASE,HOME,check

METADATA = '110e426f24d1c54a2fd25419039fa339958d45051050e6cdb7be32a060e81b1d'
PINS = {
    1067:'0807abfa93290a24905d195a36de77a13f02b2c94ff3b561e337df79ecf61f67',
    1065:'020fb56e7d2a6a4f54a6915e54f73c461600c7f4a69484270aa732997252328d',
    1061:'a2582c8b72f8cec63812353c56bcad753110fe2a06f86dff76360dce241b4ca5',
    1053:'b7eaa4ac5531f1d074856d1b7aa38401077cb4f34c03fca62fcbc6048256d98f'}
FIXED = ('1065.calibrated','1067.flat','1067.sign')


def read(path,pin):
    return json.loads(gzip.decompress(check(path,pin).read_bytes()))


def load(key,manifest,scores):
    folder = BASE/'scores'/key
    meta = read(folder/'comparisons.json.gz',manifest['files'][key])
    axis = meta['genes_by_chromosome']
    expected = ['GSE69822'] if key.startswith('GSE69822') else ['GSE33538','GSE53405']
    # Read only metadata and counts from 1022, never its competitor bank.
    with np.load(check(folder/'totals.npz',meta['totals'])) as f:
        np.testing.assert_array_equal(f['series'],expected)
        np.testing.assert_array_equal(f['chromosome'],axis)
        counts = f['counts']
    labels,blocks = [],[]
    for number,record in scores.items():
        path = HOME/f'2026-12-21-trajectory-{number}/scores/{key}.npy'
        x = np.load(check(path,record['files'][key]))
        assert x.shape==(*counts.shape,248) and np.isfinite(x).all() and (x>=0).all()
        assert (x[counts==0]==0.).all()
        rows = record['panels'][key]
        controls = list(rows)[:13]
        names = [rows['local']['model'],*controls]
        names += [f'{w}%:{a}+{b}' for a,b in combinations(controls,2) for w in (25,50,75)]
        mae = (x.sum(1)/counts.sum(1)[:,None]).mean(0)
        ref = rows['local']
        assert names[1+mae[1:].argmin()]==ref['winner']
        np.testing.assert_allclose(mae[:14],[ref['loss'],*[rows[c]['rival_loss'] for c in controls]],
                                   rtol=0.,atol=1.e-12)
        labels.extend(names)
        blocks.append(x)
    assert len(set(labels))==992 and labels[0]=='1067.linked'
    for block in blocks[1:]:
        np.testing.assert_allclose(block[:,:,13],blocks[0][:,:,13],atol=2.e-8,rtol=0.)
    return labels,(axis,counts,np.concatenate(blocks,axis=2))


def align(programs):
    axis = sorted(set().union(*(p[0] for p in programs)))
    n = len(axis)
    totals = np.zeros((3,n,programs[0][2].shape[-1]))
    counts = np.zeros((3,n))
    for start,(labels,c,t) in enumerate(programs):
        assert len(set(labels))==len(labels) and c.shape==(start+1,len(labels))
        cols = [axis.index(s) for s in labels]
        counts[start:start+len(c),cols] = c
        totals[start:start+len(c),cols] = t
    return axis,counts,totals


def schedule(width,draws):
    samples = np.random.default_rng(637).integers(width,size=(draws,width))
    freq = np.stack([(samples==k).sum(1) for k in range(width)],axis=1)
    return np.vstack([np.ones(width),1-np.eye(width),freq])


def aggregate(w,n,t,flat):
    # Recompute each program's flat denominator within the same chromosome draw.
    raw = np.empty((len(w),t.shape[-1]))
    ratio = np.empty_like(raw)
    for i in range(0,len(w),512):
        sl = slice(i,i+512)
        denom = w[sl]@n.T
        assert np.all(denom>0)
        a,b,c = [w[sl]@x/d[:,None] for x,d in zip(t,denom.T,strict=True)]
        u = (b+c)/2
        raw[sl] = (a+u)/2
        ratio[sl] = (a/a[:,[flat]]+u/u[:,[flat]])/2
    return raw,ratio


def replay(programs,axis,w,raw,ratio,flat):
    """Repeat original columns by label instead of multiplying padded matrices."""
    gap = 0.
    for j in [*range(min(len(w),len(axis)+5)),len(w)-1]:
        labels = np.repeat(axis,w[j].astype(int))
        values = []
        for orig,n,t in programs:
            idx = [orig.index(key) for key in labels if key in orig]
            values.append(np.mean([x[idx].sum(0)/c[idx].sum() for x,c in zip(t,n,strict=True)],0))
        wanted = np.mean(values,0),np.mean([v/v[flat] for v in values],0)
        for actual,expected in zip((raw[j],ratio[j]),wanted,strict=True):
            gap = max(gap,float(abs(actual-expected).max()))
            np.testing.assert_allclose(actual,expected,rtol=0.,atol=1.e-12)
    return gap


def best(x):
    ids = 1+x[:,1:].argmin(1)
    return x[np.arange(len(x)),ids],ids


def report(x,names,axis):
    first = len(axis)+1
    loss = x[:,0]
    rival,ids = best(x)
    def intervals(z):
        return {level:np.quantile(z[first:],[p,1-p]).tolist()
                for level,p in [('95',.025),('97.5',.0125),('98.75',.00625)]}
    def contrast(values,label):
        gain = values-loss
        pct = 100*gain/values
        return dict(winner=label,rival=values[0],gain=gain[0],pct=pct[0],
                    absolute=intervals(gain),relative=intervals(pct),
                    omissions=gain[1:first].tolist(),omission_pct=pct[1:first].tolist())
    groups = {'shared':contrast(rival,names[ids[0]])}
    groups.update({k:contrast(x[:,names.index(k)],k) for k in FIXED})
    ranks = 1+(x<loss[:,None]).sum(1)
    return dict(loss=loss[0],rank=int(ranks[0]),ties=int((x[0]==loss[0]).sum()-1),
                ranks=intervals(ranks),omitted_winners=[names[i] for i in ids[1:first]],
                wins=dict(Counter(names[i] for i in ids[first:])),groups=groups,
                point_errors=dict(zip(names,x[0],strict=True)))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    scores = {k:read(Path(f'results/trajectory{k}_scores.json.gz'),v) for k,v in PINS.items()}
    manifest = read(Path('results/systems_pause_scores.json.gz'),METADATA)
    panels = {}
    for genes in ('coding','modeled'):
        labels,a = load('GSE69822_'+genes,manifest,scores)
        names,b = load('Weizmann_'+genes,manifest,scores)
        assert names==labels
        axis,n,t = align([a,b])
        assert len(axis)==25 and set(a[0])-set(b[0])=={'MT'} and set(b[0])-set(a[0])=={'Y'}
        weights = schedule(len(axis),16384)
        flat = names.index('1067.flat')
        raw,ratio = aggregate(weights,n,t,flat)
        gap = replay([a,b],axis,weights,raw,ratio,flat)
        panels[genes] = dict(chromosomes=axis,counts=n.tolist(),replay_gap=gap,
                             normalized=report(ratio,names,axis),raw=report(raw,names,axis))
        del raw,ratio
    record = dict(study=1074,inputs=PINS,metadata=METADATA,draws=16384,seed=637,panels=panels)
    with Path('results/trajectory1074.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
