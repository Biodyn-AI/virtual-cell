"""1041. Literal omission, resampling, control-mixture and score replay."""
import csv
from pathlib import Path
import sys
import numpy as np

from scripts import five_expected_rank_run as prior
from scripts import protein1041_score as score
from scripts import systems_protein_shared_rank_verify as review


def verify_site(index,panel,labels,new,added,stress,rows,rescan,sizes=(16384,65536)):
    n = len(panel)
    weights = {k:np.random.default_rng([866,index,k]).multinomial(n,[1/n]*n,k)/n for k in sizes}
    allowed = set(prior.PUBLIC+prior.CONVENTIONAL)
    public = [j for j,k in enumerate(labels) if set(k.split(':')[-1].split('+'))<=allowed]
    def pool(x,names):
        return review.pool(x,names,weights,rescan)
    old = pool(panel,labels)
    controls = pool(new[:,1:],added[1:])
    full = np.r_[old[0],controls[0]]
    comparisons = dict(previous=old,controls=controls,
                       full=(full,(labels+added[1:])[full.argmin()],np.minimum(old[2],controls[2]),
                             {k:np.minimum(old[3][k],controls[3][k]) for k in weights}),
                       public=pool(panel[:,public],[labels[j] for j in public]),
                       historical=(np.full(236215,stress['best']),stress['winner'],
                                   np.array(stress['omitted']),stress['draws']))
    for k in ('coalitions1031','orderflow991','shared1037'):
        comparisons[k] = pool(panel[:,[labels.index(k)]],[k])
    for j,k in enumerate(added[1:10],1):
        comparisons[k] = pool(new[:,[j]],[k])
    assert len(rows)==len(comparisons)+12==29
    for name,rival in comparisons.items():
        assert (rows[name]['rank'] is None)==(name=='historical')
        review.review(new[:,0],rows[name],rival,weights)
    for j,key in enumerate(added[:10]):
        assert rows['previous/'+key]['rank'] is not None
        review.review(new[:,j],rows['previous/'+key],old,weights)
    for name,control in [('direct_vs_separate',8),('direct_vs_unit',9)]:
        assert rows[name]['rank'] is not None
        review.review(new[:,7],rows[name],comparisons[added[control]],weights)


def verdict(sites):
    def screen(keys):
        approved,adverse = [],[]
        for site in prior.SITES:
            comparisons = [sites[site][k] for k in keys]
            bounds = [g['absolute'][n]['97.5'] for g in comparisons for n in ('16384','65536')]
            if min(lo for lo,_ in bounds)>0 and all(r['gain']>0 and min(r['omissions'])>0 for r in comparisons):
                approved.append(site)
            if min(hi for _,hi in bounds)<0:
                adverse.append(site)
        pairs = [prior.SITES[i:i+2] for i in [0,2,4] if set(prior.SITES[i:i+2])<=set(approved)]
        return dict(sites=approved,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    main = ['previous','full']
    tests = ['conditional1041/'+k for k in ['separate','unit','displaced','no_personal','no_shared']]
    return dict(**screen(main),attribution=screen(main+tests+['direct_vs_separate','direct_vs_unit']))


def verify(root,issued,assessment,summary):
    if not __debug__:
        raise RuntimeError('Assertions required')
    sites,pred,previous,shared,stress = score.authenticate(root,issued,assessment)
    out = root/'scores'
    record = score.load_record(out/'summary.json.gz',summary)
    assert record['study']==1041 and record['plan']==score.issue.net.PLAN
    assert record['previous']==score.BEFORE and record['shared']==score.SHARED
    assert record['issue']==issued and record['assessment']==assessment and record['screen_only']
    assert list(record['sites'])==prior.SITES
    labels = review.names(previous['methods'])+review.names(score.screen.NAMES,True)
    added = review.names(score.issue.NAMES,True)
    assert len(set(labels))==len(labels)==219960 and len(set(added))==118
    assert added==record['methods'] and not set(added)&set(labels)
    with (out/'comparisons.csv').open() as f:
        assert list(csv.DictReader(f))==[{k:'' if v is None else str(v) for k,v in row.items()}
                                        for row in score.table(record['sites'])]
    answer = prior.load_module(prior.BANK/'read_targets.py',prior.READER).read_targets
    rescan = prior.load_module(score.screen.old.source.old.ROOT/'fast.py',prior.FAST).rescan
    checks = {}
    for idx,(site,people) in enumerate(sites.items()):
        panel = score.past(site,previous,shared)
        name = site+'.npy'
        saved = np.load(prior.checked(out/name,record['files'][name]))
        ends,p = pred[site]
        literal = np.stack([review.losses(q,answer(site,k)) for q,k in
                            zip(np.split(p,ends[:-1],axis=1),people,strict=True)])
        gap = float(np.max(abs(literal-saved)))
        assert literal.shape==saved.shape==(len(people),118) and gap<1.e-13
        rows = record['sites'][site]
        verify_site(idx,panel,labels,saved,added,stress[site],rows,rescan)
        checks[site] = dict(loss_gap=gap,people=len(people),comparisons=len(rows),entries=saved.size)
        print(site,checks[site],flush=True)
    assert verdict(record['sites'])==record['decision']
    print(prior.write(root/'verification.json',dict(study=1041,sites=checks,issue=issued,
          score=summary,comparison_sha256=prior.digest(out/'comparisons.csv'),decision=record['decision'])))


if __name__=='__main__':
    verify(Path(sys.argv[1]),*sys.argv[2:])
