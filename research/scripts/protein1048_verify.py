"""1048. Reconstruct ranks, direct changes, pair mixtures, draws and decisions."""
import csv
from pathlib import Path
import sys
import numpy as np
from scripts import systems_protein_shared_rank_verify as raw
from scripts import protein1048_score as score

prior = score.prior
METHODS = ['rehearse1048']+['rehearse1048/'+v for v in
           ['fixed','clean','original','displaced','fixed_original','clean_original',
            'direct','direct_fixed','direct_clean']]


def verify_site(index,panel,labels,new,extra,added,stress,rows,rescan,sizes=(16384,65536)):
    n = len(panel)
    assert panel.shape==(n,len(labels)) and new.shape==(n,118) and extra.shape==(n,2)
    assert added==raw.names(METHODS,True)
    weights = {k:np.random.default_rng([866,index,k]).multinomial(n,[1/n]*n,k)/n for k in sizes}
    allowed = set(prior.PUBLIC+prior.CONVENTIONAL)
    public = [j for j,k in enumerate(labels) if set(k.split(':')[-1].split('+'))<=allowed]
    if len(labels)==220196:
        assert len(public)==590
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
    for k in ('coalitions1031','orderflow991','shared1037','conditional1041','transport1044'):
        comparisons[k] = pool(panel[:,[labels.index(k)]],[k])
    for j,k in enumerate(added[1:10],1):
        comparisons[k] = pool(new[:,[j]],[k])
    assert len(rows)==len(comparisons)+18==37
    for row in rows.values():
        for key in ('absolute','intervals'):
            assert set(map(int,row[key]))==set(sizes)
    for name,rival in comparisons.items():
        assert (rows[name]['rank'] is None)==(name=='historical')
        raw.review(new[:,0],rows[name],rival,weights)
    for j,key in enumerate(added[:10]):
        assert rows['previous/'+key]['rank'] is not None
        raw.review(new[:,j],rows['previous/'+key],old,weights)
    for j,key in enumerate(('direct_vs_scale','fixed_vs_scale','clean_vs_scale'),7):
        name = 'transport1044/direct'
        raw.review(new[:,j],rows[key],pool(panel[:,[labels.index(name)]],[name]),weights)
    name = 'conditional1041/direct_joint'
    raw.review(new[:,7],rows['direct_vs_original'],pool(panel[:,[labels.index(name)]],[name]),weights)
    for key,j in [('direct_vs_fixed',8),('direct_vs_clean',9)]:
        raw.review(new[:,7],rows[key],comparisons[added[j]],weights)
    for j,name in enumerate(('unadapted','displaced')):
        raw.review(new[:,7],rows['direct_vs_'+name],pool(extra[:,[j]],['raw/'+name]),weights)


def verdict(sites):
    primary = ['previous','full']
    def bounds(site,keys):
        return [sites[site][k]['absolute'][n]['97.5'] for k in keys for n in ('16384','65536')]
    adverse = [s for s in prior.SITES if min(hi for _,hi in bounds(s,primary))<0]
    def screen(keys):
        approved = []
        for site in prior.SITES:
            comparisons = [sites[site][k] for k in keys]
            if min(lo for lo,_ in bounds(site,keys))>0 and all(
                    r['gain']>0 and min(r['omissions'])>0 for r in comparisons):
                approved.append(site)
        pairs = [prior.SITES[i:i+2] for i in [0,2,4] if set(prior.SITES[i:i+2])<=set(approved)]
        return dict(sites=approved,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    tests = [*METHODS[1:5],'direct_vs_fixed','direct_vs_clean','direct_vs_unadapted']
    return dict(**screen(primary),attribution=screen(primary+tests))


def verify(root,issued,assessment,summary):
    if not __debug__:
        raise RuntimeError('Assertions required')
    sites,pred,banks,stress = score.authenticate(root,issued,assessment)
    out = root/'scores'
    record = score.old.old.load_record(out/'summary.json.gz',summary)
    assert record['study']==1048 and record['plan']==score.issue.net.PLAN
    assert record['parent']==score.SCALE and list(score.issue.NAMES)==METHODS
    assert record['issue']==issued and record['assessment']==assessment and record['screen_only']
    assert list(sites)==list(record['sites'])==prior.SITES
    assert set(record['files'])=={site+'.npz' for site in sites}
    labels = raw.names(banks[0]['methods'])
    assert len(labels)==219842
    for bank in banks[1:]:
        names = raw.names(bank['methods'][:10],True)
        assert names==bank['methods'] and len(names)==118
        labels.extend(names)
    added = raw.names(METHODS,True)
    assert len(set(labels))==len(labels)==220196 and len(set(added))==118
    assert added==record['methods'] and not set(added)&set(labels)
    with (out/'comparisons.csv').open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows)==444 and rows==[{k:'' if v is None else str(v) for k,v in row.items()}
                                        for row in score.table(record['sites'])]
    answer = prior.load_module(prior.BANK/'read_targets.py',prior.READER).read_targets
    rescan = prior.load_module(score.screen.old.source.old.ROOT/'fast.py',prior.FAST).rescan
    checks = {}
    for idx,(site,people) in enumerate(sites.items()):
        panel = score.past(site,banks)
        name = site+'.npz'
        with np.load(prior.checked(out/name,record['files'][name])) as f:
            saved,extra = f['losses'],f['extra']
        ends,p,other = pred[site]
        literal = []
        for q,o,k in zip(np.split(p,ends[:-1],axis=1),np.split(other,ends[:-1],axis=1),people,strict=True):
            target = answer(site,k)
            literal.append(np.r_[raw.losses(q,target),np.mean((o-raw.ranks(target))**2,(1,2))])
        gap = float(np.max(abs(np.stack(literal)-np.column_stack([saved,extra]))))
        assert gap<1.e-13
        rows = record['sites'][site]
        verify_site(idx,panel,labels,saved,extra,added,stress[site],rows,rescan)
        checks[site] = dict(loss_gap=gap,people=len(people),comparisons=len(rows),entries=saved.size+extra.size)
        print(site,checks[site],flush=True)
    assert verdict(record['sites'])==record['decision']
    print(prior.write(root/'verification.json',dict(study=1048,sites=checks,issue=issued,
          score=summary,comparison_sha256=prior.digest(out/'comparisons.csv'),decision=record['decision'])))


if __name__=='__main__':
    verify(Path(sys.argv[1]),*sys.argv[2:])
