"""1037. Replay integer ties, literal control blends and every participant draw."""
from itertools import combinations
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_protein_shared_rank_score as scorer
from scripts import five_expected_rank_run as prior


def ranks(targets):
    values = []
    for z in targets.T:
        ordered = np.sort(z)
        values.append((ordered.searchsorted(z)+ordered.searchsorted(z,side='right'))/(2*len(z)))
    return np.column_stack(values)


def names(methods,controls=False):
    pairs = list(combinations(methods[int(controls):],2))
    return list(methods)+[prefix+a+'+'+b for prefix in ('','25:','75:') for a,b in pairs]


def losses(pred,targets):
    y = ranks(targets)
    result = [np.mean((p-y)**2) for p in pred]
    for w in (.5,.25,.75):
        for a,b in combinations(pred[1:],2):
            result.append(np.mean((w*a+(1-w)*b-y)**2))
    return np.array(result)


def pool(matrix,labels,weights,rescan):
    # The independent resampler bounds columns by rearrangement and works
    # on differences. Add back the common anchor after each minimum.
    points = matrix.mean(0)
    anchor = matrix[:,points.argmin()]
    joined = np.column_stack([matrix,anchor])
    minima = {n:rescan(joined,w)+w@anchor for n,w in weights.items()}
    leave = ((matrix.sum(0)-matrix)/(len(matrix)-1)).min(1)
    return points,labels[points.argmin()],leave,minima


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-11)


def review(y,row,reference,weights):
    points,label,omitted,draws = reference
    best = min(points)
    assert row['winner']==label and row['rivals']==len(points)
    if row['rank'] is not None:
        assert row['rank']==1+int(np.sum(points<y.mean()))
    near([row['loss'],row['rival'],row['gain'],row['percent']],
         [y.mean(),best,best-y.mean(),100*(best-y.mean())/best])
    leave = np.array([np.delete(y,j).mean() for j in range(len(y))])
    near(row['omissions'],100*(omitted-leave)/omitted)
    for k,w in weights.items():
        delta = draws[k]-w@y
        for key,values in [('absolute',delta),('intervals',100*delta/draws[k])]:
            entries = row[key][k if k in row[key] else str(k)]
            assert set(entries)=={'95','97.5','99.375'}
            for level,pair in entries.items():
                lo = .5-float(level)/200.
                near(pair,np.percentile(values,[100*lo,100*(1-lo)]))


def site_review(idx,old,methods,new,added,stress,rows,original,rescan):
    n = len(old)
    w = {k:np.random.default_rng([866,idx,k]).multinomial(n,[1/n]*n,k)/n for k in (16384,65536)}
    previous = names(methods)
    assert len(previous)==len(set(previous))==219842 and old.shape==(n,219842)
    allowed = set(prior.PUBLIC+prior.CONVENTIONAL)
    public = [j for j,k in enumerate(previous) if set(k.split(':')[-1].split('+'))<=allowed]
    assert len(public)==590
    before = pool(old,previous,w,rescan)
    benchmarks = pool(old[:,public],[previous[j] for j in public],w,rescan)
    controls = pool(new[:,1:],added[1:],w,rescan)
    # Match the original 1031 participant omissions to guard row order.
    earlier = old[:,methods.index('coalitions1031')]
    review(earlier,original['public'],benchmarks,w)
    history = np.full(236215,stress['best']),stress['winner'],np.array(stress['omitted']),stress['draws']
    assert rows['historical']['rank'] is None
    references = dict(previous=before,public=benchmarks,controls=controls,historical=history)
    points = np.r_[before[0],controls[0]]
    references['full'] = (points,(previous+added[1:])[points.argmin()],
                          np.minimum(before[2],controls[2]),{k:np.minimum(before[3][k],controls[3][k]) for k in w})
    for key in ('coalitions1031','orderflow991'):
        references[key] = pool(old[:,[methods.index(key)]],[key],w,rescan)
    review(earlier,original['orderflow991'],references['orderflow991'],w)
    for j,key in enumerate(added[1:10],1):
        references[key] = pool(new[:,[j]],[key],w,rescan)
    for key,reference in references.items():
        if key!='historical':
            assert rows[key]['rank'] is not None
        review(new[:,0],rows[key],reference,w)
    for j,key in enumerate(added[:10]):
        assert rows['previous/'+key]['rank'] is not None
        review(new[:,j],rows['previous/'+key],before,w)
    assert rows['joint_vs_independent']['rank'] is not None
    review(new[:,1],rows['joint_vs_independent'],references[added[2]],w)
    assert len(rows)==len(references)+11==27


def decisions(sites):
    def screen(keys):
        passed,adverse = [],[]
        for site in prior.SITES:
            comparisons = [sites[site][k] for k in keys]
            bounds = [g['absolute'][n]['97.5'] for g in comparisons for n in ('16384','65536')]
            if all(g['gain']>0 and all(x>0 for x in g['omissions']) for g in comparisons) and min(lo for lo,_ in bounds)>0:
                passed.append(site)
            if min(hi for _,hi in bounds)<0:
                adverse.append(site)
        pairs = [prior.SITES[j:j+2] for j in (0,2,4) if set(prior.SITES[j:j+2])<=set(passed)]
        return dict(sites=passed,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    keys = ['previous','full']
    return dict(**screen(keys),attribution=screen(keys+['joint_vs_independent','orderflow991','shared1037/displaced']))


def verify(root,previous,prior_pin,issue_pin,lock,assessment,score_pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    sites,packets,data,stress = scorer.authenticate(root,previous,prior_pin,issue_pin,lock,assessment)
    dest = root/'scores'
    record = json.loads(gzip.decompress(prior.checked(dest/'summary.json.gz',score_pin).read_bytes()))
    assert record['study']==1037 and record['previous']==prior_pin and record['issue']==issue_pin
    assert record['assessment']==assessment and record['lock']==lock and record['plan']==scorer.PLAN
    assert record['screen_only'] and list(record['sites'])==prior.SITES
    assert set(record['files'])=={site+'.npy' for site in sites}
    added = names(prior.read(root/'issued.json')['names'],True)
    assert record['methods']==added and len(set(added))==118
    rescan = prior.load_module(scorer.old.source.old.ROOT/'fast.py',prior.FAST).rescan
    answer = prior.load_module(prior.BANK/'read_targets.py',prior.READER).read_targets
    checks = {}
    for idx,(site,people) in enumerate(sites.items()):
        file = site+'.npy'
        old = np.load(prior.checked(previous/file,data['files'][file]))
        saved = np.load(prior.checked(dest/file,record['files'][file]))
        ends,pred = packets[site]
        panel = np.stack([losses(p,answer(site,k)) for p,k in
                          zip(np.split(pred,ends[:-1],axis=1),people,strict=True)])
        gap = float(np.max(abs(panel-saved)))
        assert panel.shape==saved.shape==(len(people),118) and gap<1.e-13
        rows = record['sites'][site]
        site_review(idx,old,data['methods'],saved,added,stress[site],rows,data['sites'][site],rescan)
        checks[site] = dict(loss_gap=gap,people=len(people),comparisons=len(rows),entries=panel.size)
        print('Replayed',site,checks[site],flush=True)
    assert record['decision']==decisions(record['sites'])
    proof = dict(study=1037,issue=issue_pin,score=score_pin,previous=prior_pin,
                 assessment=assessment,sites=checks,decision=record['decision'],screen_only=True)
    print(prior.write(root/'review.json',proof),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
