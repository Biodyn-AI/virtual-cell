"""One fixed protein method across cohorts. A secondary deployment diagnostic."""
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
from scripts import protein1070_score as old
from scripts.protein1070_score import prior,screen,fit,load_record

PLAN = '4441d30af03e61d321efeccd52a6cf27951b317f416e0536ae3139c91efc4978'
ISSUE = '2698ddf5895d566fbc31c4608fb23bb98ea5276d5650cefc2e5ca4f2dd9c4f1a'
SOURCE = '1e44c34d38bd6259130f5fdb3edc58d89f83192b56abee21b984fa1d6c0e9e52'
PREVIOUS = fit.ROOT.parent/'2026-12-21-protein-1070'
FIXED = ['context1059','graph1070/basic','graph1070/shuffled']


def weights(n,draws=16384):
    groups = np.repeat(np.arange(6),n)
    base = 1./np.asarray(n)[groups]/6
    leave = np.tile(base,(len(groups),1))
    for j,g in enumerate(groups):
        leave[j,groups==g] = 1./(n[g]-1)/6
        leave[j,j] = 0.
    cohort = np.array([base*(groups!=g)*6/5 for g in range(6)])
    pair = np.array([base*(groups//2!=g)*1.5 for g in range(3)])
    rng = np.random.default_rng(1073)
    sample = np.column_stack([rng.multinomial(m,[1/m]*m,draws)/m/6 for m in n])
    exact = np.array([np.bincount(g,minlength=6) for g in product(range(6),repeat=6)])/6
    return np.vstack([base,leave,cohort,pair,sample]),exact


def scan(w,x,groups,width=384):
    minima,which = {},{}
    for key,ids in groups.items():
        best = np.full(len(w),np.inf)
        winner = np.zeros(len(w),int)
        for start in range(0,len(ids),width):
            cols = np.asarray(ids[start:start+width])
            z = w@x[:,cols]
            i = z.argmin(1)
            v = z[np.arange(len(w)),i]
            take = v<best
            best[take],winner[take] = v[take],cols[i[take]]
        minima[key],which[key] = best,winner
    return minima,which


def losses():
    info = load_record(PREVIOUS/'scores/summary.json.gz',SOURCE)
    prior.checked(Path('results/protein1070_scores.json.gz'),SOURCE)
    sites,_,banks,_ = old.authenticate(PREVIOUS,ISSUE,info['assessment'])
    labels,_,groups = screen.old.fields(banks[0]['methods'])
    for item in (*banks[1:],info):
        labels.extend(item['methods'])
    assert len(set(labels))==len(labels)==220550 and len(groups['public'])==590
    index = labels.index('graph1070')
    all_people = []
    for site,people in sites.items():
        filename = site+'.npz'
        with np.load(prior.checked(PREVIOUS/'scores'/filename,info['files'][filename])) as f:
            table = np.column_stack([old.past(site,banks),f['losses']])
        assert table.shape==(len(people),len(labels)) and np.isfinite(table).all()
        point = table.mean(0)
        row = info['sites'][site]['full']
        assert labels[point.argmin()]==row['winner']
        np.testing.assert_allclose([point[index],min(point)],[row['loss'],row['rival']],atol=1.e-14,rtol=0.)
        print(site,len(people),row['winner'],flush=True)
        all_people.append(table)
    return labels,index,np.asarray(groups['public']),all_people


def report(labels,index,public,blocks,folder):
    rivals = np.delete(np.arange(len(labels)),index)
    groups = dict(shared=rivals,public=public,**{k:[labels.index(k)] for k in FIXED},nominee=[index])
    sites = np.stack([x.mean(0) for x in blocks])
    w,exact = weights([len(x) for x in blocks])
    # Only 462 distinct count vectors occur in the ordered cohort resamples.
    counts,inverse = np.unique(exact,axis=0,return_inverse=True)
    by_site = np.arange(6)
    averages = np.vstack([sites[by_site!=i].mean(0) for i in by_site])
    values,winners = scan(w,np.vstack(blocks),groups)
    b,_ = scan(counts,sites,groups)
    p = sites.mean(0)
    n = sum(map(len,blocks))
    record = dict(study=1073,source=SOURCE,plan=PLAN,people=n,alternatives=len(rivals),
                  rank=1+int(sum(p<p[index])),loss=p[index],
                  beats_everywhere=int(np.all(sites>sites[:,index:index+1],axis=0).sum()),
                  loses_everywhere=int(np.all(sites<sites[:,index:index+1],axis=0).sum()),
                  groups={})
    with (folder/'replicates.npz').open('xb') as f:
        np.savez_compressed(f,**values,**{'cohort_'+k:v[inverse] for k,v in b.items()},
                            **{'id_'+k:v for k,v in winners.items()})
    for k,ids in groups.items():
        if k=='nominee':
            continue
        z = values[k]
        g = 100.*(z-values['nominee'])/z
        site_draw = b[k][inverse]
        e = 100.*(site_draw-b['nominee'][inverse])/site_draw
        np.testing.assert_allclose(z[1+n:7+n],averages[:,ids].min(1),atol=1.e-14,rtol=0.)
        interval = lambda x:np.quantile(x,[.0125,.9875]).tolist()
        record['groups'][k] = dict(winner=labels[winners[k][0]],loss=z[0],gain_pct=g[0],
            person_interval=interval(g[-16384:]),cohort_interval=interval(e),worst_person=min(g[1:1+n]),
            site_omissions=g[1+n:7+n].tolist(),pair_omissions=g[7+n:10+n].tolist())
        print(k,record['groups'][k]['winner'],g[0],interval(g[-16384:]),flush=True)
    return record


def run(root,lock):
    fit.old.net.frozen(root,'score',lock)
    prior.checked(Path('docs/protein1073_plan.md'),PLAN)
    labels,index,public,blocks = losses()
    proof = report(labels,index,public,blocks,root)
    proof.update(lock=lock,replicates=prior.digest(root/'replicates.npz'))
    print(prior.write(root/'summary.json',proof))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
