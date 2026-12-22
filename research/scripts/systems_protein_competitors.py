"""Study 963. Which competitors can outperform the same predictor at multiple sites?"""
from pathlib import Path
import gzip
import json
import sys
import numpy as np

from scripts import five_expected_rank_run as prior


SOURCE = prior.BASE/'2026-12-19-systems-protein-repeatability'/'scores'
REPORT = '4debfc20d50c7c20ccd28e7fd5e9fdb8f5184851aae6a21b280ea7eca8988ad1'
PLAN = '6262dd9a37dd9a73b7d85c3b2994fd33db1221f06edab2a7c41ae2fcf3538bbe'
GROUPS = ((0,1),(2,3),(4,5),tuple(range(6)))
DRAWS = 16384


def design(indices):
    n = indices.shape[1]
    out = np.zeros((len(indices),n))
    np.add.at(out,(np.arange(len(indices))[:,None],indices),1)
    return out/n


def omit(panel):
    return (panel.sum(0)-panel)/(len(panel)-1)


def leads(scores,nominee):
    reference = scores[:,nominee,None]
    return 100*(reference-scores)/reference


def best(margins,names):
    lowest = np.min(margins,axis=0)
    j = lowest.argmax()
    return dict(name=names[j],sites=margins[:,j].tolist(),lead=lowest[j],
                count=int((lowest>1.e-9).sum()))


def resample(panels,counts,nominee,views,individual,block=64):
    """Take a minimum over sites for each method before maximizing over methods."""
    n = len(counts[0])
    common = {k:np.empty((n,len(GROUPS))) for k in views}
    rivals = {k:np.empty((n,len(panels))) for k in individual}
    for lo in range(0,n,block):
        rows = slice(lo,lo+block)
        overall = None
        for g,group in enumerate(GROUPS[:-1]):
            paired = None
            for site in group:
                means = counts[site][rows]@panels[site]
                for k,ids in individual.items():
                    rivals[k][rows,site] = means[:,ids].min(1)
                margin = leads(means,nominee)
                paired = margin if paired is None else np.minimum(paired,margin,out=paired)
            for k,ids in views.items():
                common[k][rows,g] = paired[:,ids].max(1)
            overall = paired if overall is None else np.minimum(overall,paired,out=overall)
        for k,ids in views.items():
            common[k][rows,-1] = overall[:,ids].max(1)
        if lo%2048==0:
            print('Completed through',min(n,lo+block),flush=True)
    return common,rivals


def intervals(x):
    return {k:np.quantile(x,[p,1-p],axis=0).tolist()
            for k,p in [('95',.025),('97.5',.0125),('99.375',.003125)]}


def comparisons(panels,names,nominee,counts,rivals,individual,receipt):
    def gain(predicted,benchmark):
        diff = benchmark-predicted
        return np.stack([diff,100*diff/benchmark],axis=-1)
    sites = {}
    for j,(site,panel) in enumerate(zip(prior.SITES,panels,strict=True)):
        study = receipt['sites'][site]
        means = panel.mean(0)
        omitted = omit(panel)
        draws = counts[j]@panel[:,nominee]
        comparisons = {}
        for label,ids in individual.items():
            winner = ids[np.argmin(means[ids])]
            point = gain(means[nominee],means[winner])
            leave = gain(omitted[:,nominee],omitted[:,ids].min(1))
            if label in study:
                earlier = study[label]
                prior.check(names[winner]==earlier['winner'],'Different winner')
                np.testing.assert_allclose(point,[earlier['gain'],earlier['percent']],atol=1.e-12,rtol=0.)
                np.testing.assert_allclose(leave[:,1],earlier['omissions'],atol=1.e-11,rtol=0.)
            comparisons[label] = dict(winner=names[winner],gain=point.tolist(),omissions=leave.tolist(),
                                      intervals=intervals(gain(draws,rivals[label][:,j])))
        sites[site] = comparisons
    return sites


def run(root):
    prior.checked(prior.REPO/'docs/systems_protein_competitors_plan.md',PLAN)
    receipt = json.loads(gzip.decompress(prior.checked(SOURCE/'comparisons.json.gz',REPORT).read_bytes()))
    methods = receipt['methods']
    names,spec = prior.model.field(methods)
    i,j = spec[:,:2].astype(int).T
    nominee = methods.index('repeat960')
    public = np.isin(methods,prior.PUBLIC+prior.CONVENTIONAL)
    views = dict(previous=np.flatnonzero(j<nominee),eligible=np.flatnonzero((i!=nominee)&(j!=nominee)))
    individual = dict(constant=np.array([names.index('constant')]),public=np.flatnonzero(public[i]&public[j]),
                      full=np.flatnonzero(np.arange(len(names))!=nominee),
                      adaptive_joint=np.array([names.index('adaptive_joint')]))
    prior.check([len(names),nominee,len(individual['public']),len(views['previous']),
                 len(views['eligible'])]==[94376,236,590,83426,93625],'Wrong field')
    panels,counts = [],[]
    for k,site in enumerate(prior.SITES):
        path = prior.checked(SOURCE/(site+'.npy'),receipt['participant'][site])
        panel = np.load(path,allow_pickle=False)
        prior.check(panel.shape[1]==len(names) and np.isfinite(panel).all() and panel.min()>0,'Scores')
        panels.append(panel)
        n = len(panel)
        counts.append(design(np.random.default_rng(96300+k).integers(n,size=(DRAWS,n))))
    prior.check(sum(map(len,panels))==140,'Roster')
    common,rivals = resample(panels,counts,nominee,views,individual)
    sites = comparisons(panels,names,nominee,counts,rivals,individual,receipt)
    margins = leads(np.stack([panel.mean(0) for panel in panels]),nominee)
    worst = np.stack([leads(omit(panel),nominee).min(0) for panel in panels])
    comparison = {}
    for key,ids in views.items():
        labels = [names[i] for i in ids]
        comparison[key] = []
        for g,group in enumerate(GROUPS):
            point = best(margins[np.ix_(group,ids)],labels)
            robust = best(worst[np.ix_(group,ids)],labels)
            comparison[key].append(dict(sites=[prior.SITES[i] for i in group],point=point,omitted=robust,
                                        intervals=intervals(common[key][:,g])))
            print(key,g,point['name'],round(point['lead'],6),point['count'],robust['count'],flush=True)
    draws = root/'draws.npz'
    with draws.open('xb') as f:
        np.savez(f,**common,**rivals)
    print(prior.write(root/'summary.json',dict(study=963,source=REPORT,plan=PLAN,code=prior.digest(Path(__file__)),
                    draws=prior.digest(draws),sites=sites,common=comparison)))


if __name__=='__main__':
    run(Path(sys.argv[1]))
