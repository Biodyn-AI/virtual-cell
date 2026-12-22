"""Reselect the full historical protein competitor field at every resample."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.protein1100 import NAMES, SOURCE, prev, historical as h


def summarize(costs, names, draws):
    means = costs.mean(0)
    n = len(costs)
    omitted = ((costs.sum(0)-costs)/(n-1)).min(1)
    sampled = {}
    for size,counts in draws.items():
        sampled[size] = np.concatenate([(c@costs).min(1)/n for c in np.array_split(counts, max(1,size//1024))])
    return means,names[means.argmin()],omitted,sampled


def passes(row):
    return min(row['gain'],min(row['omissions']),*[v['97.5'][0] for v in row['absolute'].values()])>0.


def evaluate(costs, names, previous, public, i):
    counts = {n:h.screen.old.ceiling.counts(len(costs),i,n) for n in h.DRAWS}
    additional = summarize(costs[:,1:],names[1:],counts)
    full = h.union(previous,additional)
    y = costs[:,0]
    comparisons = {}
    for key,(scores,winner,omitted,draws) in [('full',full),('public',public)]:
        comparisons[key] = h.base.contrast(y,winner,int(1+(scores<y.mean()).sum()),len(scores),
                                           scores.min(),omitted,draws,counts)
    for k in [*NAMES[1:],*prev.NAMES]:
        comparisons[k] = h.base.fixed(y,costs[:,names.index(k)],k,counts)
    return comparisons


def score(root):
    folder, source = root/'protein1100', root.parent/SOURCE
    issued = prev.read(Path('results/protein1100_issued.json'))
    prior = prev.read(prev.checked(source/'issued.json',h.ISSUE))
    assert issued['source']==h.ISSUE and issued['names']==NAMES and prior['names']==prev.NAMES
    info = prev.read(prev.checked(source/'field/index.json',h.FIELD))
    sites = prev.bank.source.site_map()
    reader = h.base.reader()
    reports,points,pub,files = {},[],[],{}
    for i,(site,people) in enumerate(sites.items()):
        name = site+'.npz'
        with np.load(prev.checked(folder/name,issued['files'][name])) as f, \
                np.load(prev.checked(source/name,prior['files'][name])) as old:
            np.testing.assert_equal(f['ids'],old['ids'])
            np.testing.assert_equal(f['ends'],old['ends'])
            ends = f['ends']
            pred = np.concatenate([f['pred'],old['pred']])
        rows = []
        for key,block in zip(people,np.split(pred,ends[:-1],axis=1),strict=True):
            y = h.base.targets(reader,h.prior.SITES,site,key)
            methods,costs = h.screen.losses(block,y,NAMES+prev.NAMES)
            rows.append(costs)
        assert len(methods)==377 and np.isfinite(rows).all()
        panel = np.stack(rows)
        # Reproduce all 118 old predictions and their pairwise controls on the same roster.
        with np.load(source/'scores'/name) as f:
            old_methods,_ = h.screen.losses(block[len(NAMES):],y,prev.NAMES)
            np.testing.assert_allclose(panel[:,[methods.index(k) for k in old_methods]],f['losses'],atol=1e-14,rtol=0.)
        files[name] = prev.bank.save(folder/('loss_'+name),losses=panel)
        with np.load(prev.checked(source/'field'/name,info['files'][name])) as f:
            assert f['people'].tolist()==list(people)
            previous,public = h.stored(f,'previous'),h.stored(f,'public')
        points.append(np.r_[panel.mean(0),previous[0]])
        pub.append(public[0])
        reports[site] = evaluate(panel,methods,previous,public,i)
    scores = np.mean(points,axis=0)
    best = scores[1:].min()
    existing = np.mean(pub,axis=0).min()
    common = dict(loss=scores[0],best=best,rank=int(1+(scores<scores[0]).sum()),total=len(scores),
                  pct=100*(1-scores[0]/best),public=existing,public_pct=100*(1-scores[0]/existing),
                  methods=dict(zip(methods,scores[:len(methods)])))
    def decision(keys):
        wins = [s for s,g in reports.items() if all(passes(g[k]) for k in keys)]
        adverse = [s for s,g in reports.items()
                   if any(v['97.5'][1]<0 for k in keys for v in g[k]['absolute'].values())]
        return dict(passing=wins,adverse=adverse,pairs=[p for p in h.base.PAIRS if not adverse and set(p)<=set(wins)])
    return dict(sites=reports,common=common,files=files,screen=decision(['full']),
                attribution=decision(['full','old_only']))


if __name__=='__main__':
    print(json.dumps(score(Path(sys.argv[1])),indent=2,allow_nan=False))
