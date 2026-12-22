"""1070. Reconstruct tied ranks, participant errors and all resampled competitions."""
import csv
from pathlib import Path
import sys
import numpy as np
from scripts import protein1070_score as score
from scripts.protein1070_score import prior,fit
from scripts import systems_protein_shared_rank_verify as raw

LOCK = '95a7b46356e3b287645d9bbbbef8fc1f849d8c24c03e723b47b3409dcba1b538'
METHODS = ['graph1070']+['graph1070/'+v for v in
           ('visible','basic','anchor','shared','individual','strong','weak','one','shuffled')]


def registry(rows):
    groups = {'full','previous','public','historical','controls'}
    fixed = {'coalitions1031','orderflow991','context1059',*METHODS[1:]}
    assert set(rows)==groups|fixed|{'previous/'+k for k in METHODS}


def verify_site(index,panel,labels,new,added,stress,rows,rescan):
    n = len(panel)
    weights = {k:np.random.default_rng([866,index,k]).multinomial(n,[1/n]*n,k)/n for k in [16384,65536]}
    allowed = set(prior.PUBLIC+prior.CONVENTIONAL)
    public = [j for j,k in enumerate(labels) if set(k.split(':')[-1].split('+'))<=allowed]
    registry(rows)
    assert len(public)==590 and len(rows)==27 and panel.shape==(n,220432)
    def pool(x,names):
        return raw.pool(x,names,weights,rescan)
    old = pool(panel,labels)
    controls = pool(new[:,1:],added[1:])
    full = np.r_[old[0],controls[0]]
    comparisons = dict(previous=old,controls=controls,
                       full=(full,(labels+added[1:])[full.argmin()],np.minimum(old[2],controls[2]),
                             {k:np.minimum(old[3][k],controls[3][k]) for k in weights}),
                       public=pool(panel[:,public],[labels[j] for j in public]),
                       historical=(np.full(236215,stress['best']),stress['winner'],
                                   np.array(stress['omitted']),stress['draws']))
    for k in ('coalitions1031','orderflow991','context1059'):
        comparisons[k] = pool(panel[:,[labels.index(k)]],[k])
    for j,k in enumerate(added[1:10],1):
        comparisons[k] = pool(new[:,[j]],[k])
    for key,value in comparisons.items():
        assert (rows[key]['rank'] is None)==(key=='historical')
        raw.review(new[:,0],rows[key],value,weights)
    for j,k in enumerate(added[:10]):
        raw.review(new[:,j],rows['previous/'+k],old,weights)


def decision(sites):
    def ok(s,k):
        r = sites[s][k]
        return min(r['gain'],min(r['omissions']),*[v['97.5'][0] for v in r['absolute'].values()])>0
    rivals = ['full','previous']
    bad = [s for s,g in sites.items() if min(v['97.5'][1] for k in rivals for v in g[k]['absolute'].values())<0]
    def passing(tests):
        wins = [s for s in sites if all(ok(s,k) for k in tests)]
        pairs = [prior.SITES[i:i+2] for i in range(0,6,2) if set(prior.SITES[i:i+2])<=set(wins)]
        return dict(sites=wins,adverse=bad,pairs=pairs,qualifies=bool(pairs) and not bad)
    ablations = ['graph1070/'+s for s in ['visible','basic','anchor','shuffled']]
    return dict(**passing(rivals),attribution=passing(rivals+ablations))


def verify(root,issued,summary):
    sites,proof,banks,stress = score.authenticate(root,issued,LOCK)
    dest = root/'scores'
    record = score.load_record(dest/'summary.json.gz',summary)
    assert record['study']==1070 and record['plan']==proof['plan']==fit.PLAN
    assert proof['names']==METHODS and banks[-1]['issue']==fit.PARENT
    assert record['issue']==issued and record['assessment']==LOCK and record['parent']==score.SCORED
    labels = raw.names(banks[0]['methods'])
    for item in banks[1:]:
        assert raw.names(item['methods'][:10],True)==item['methods']
        labels.extend(item['methods'])
    added = raw.names(METHODS,True)
    assert len(set(labels))==len(labels)==220432 and len(set(added))==118 and record['methods']==added
    assert list(record['sites'])==list(sites)==prior.SITES
    with (dest/'comparisons.csv').open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows)==324 and rows==[{k:'' if v is None else str(v) for k,v in row.items()}
                                        for row in score.table(record['sites'])]
    answer = prior.load_module(prior.BANK/'read_targets.py',prior.READER).read_targets
    rescan = prior.load_module(score.screen.old.source.old.ROOT/'fast.py',prior.FAST).rescan
    checks = {}
    for idx,(site,people) in enumerate(sites.items()):
        name = site+'.npz'
        with np.load(prior.checked(fit.ROOT/'scores'/name,banks[-1]['files'][name])) as f:
            assert f['losses'].shape==(len(people),118)
            panel = np.concatenate((score.old.past(site,banks[:-1]),f['losses']),axis=1)
        with np.load(prior.checked(dest/name,record['files'][name])) as f:
            saved = f['losses']
            assert saved.shape==(len(people),118)
        # Recheck the roster against the original 1048 profiles without using the scorer loader.
        with np.load(prior.checked(root/name,proof['files'][name])) as f, np.load(fit.base.ROOT/'profiles'/name) as ref:
            np.testing.assert_array_equal(f['ids'],ref['ids'])
            np.testing.assert_array_equal(f['ends'],ref['ends'])
            ends,pred = f['ends'],f['pred']
            assert pred.shape==(10,len(f['ids']),6) and np.isfinite(pred).all()
            assert len(ends)==len(people) and ends[-1]==pred.shape[1] and np.all(np.diff(np.r_[0,ends])>0)
        literal = np.stack([raw.losses(q,answer(site,k)) for q,k in
                            zip(np.split(pred,ends[:-1],axis=1),people,strict=True)])
        raw.near(saved,literal)
        verify_site(idx,panel,labels,saved,added,stress[site],record['sites'][site],rescan)
        checks[site] = dict(loss_gap=float(abs(saved-literal).max()),people=len(people),comparisons=27)
        print(site,checks[site],flush=True)
    assert decision(record['sites'])==record['decision']
    return prior.write(root/'verification.json',dict(study=1070,sites=checks,issue=issued,
                       score=summary,comparison_sha256=prior.digest(dest/'comparisons.csv'),decision=record['decision']))


if __name__=='__main__':
    print(verify(Path(sys.argv[1]),*sys.argv[2:]))
