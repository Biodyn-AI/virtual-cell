"""Study 874. Compare signed recall at equal budgets across every eligible historical score."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata

from scripts import systems_egf_program_transfer_test as magnitude
from scripts import systems_egf_shortlist as existing
from scripts import systems_egf_priority as issue
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare

PLAN = 'bc56ca6725d9ff49097543e882958e6c5ee2c6d113f919b4b724717d4b5b9ca8'
PREVIOUS = '4c2e8ee7b27e757a3f838796965bf524f54f6825a1856f0f295e5f8c6b35b5de'
PRIOR = '5d6f2c5356e3a1e4e928e9f1b8c44e6a3a25c3ce18f3cdb718a4e3831fc924ed'
CODE = ('scripts/systems_egf_priority_test.py','tests/test_systems_egf_priority_test.py',*magnitude.CODE,*issue.CODE)
NEW = ['873.'+s for s in issue.model.NAMES]
NOMINEE = NEW[0]
SINGLES = magnitude.SINGLES+NEW
old = magnitude.old


def field():
    prior,raw = build_field(magnitude.SINGLES)
    mixed,standardized = build_field(SINGLES)
    start,k = len(magnitude.SINGLES),len(SINGLES)
    labels = SINGLES+prior[start:]+['percentile.'+s for s in mixed[k:]]
    spec = ([(i,i,1.,False) for i in range(k)]+[(a,b,w,False) for a,b,w in raw[start:]]
            +[(a,b,w,True) for a,b,w in standardized[k:]])
    a,b = np.asarray([s[:2] for s in spec]).T
    eligible = (a!=start)&(b!=start)
    historical = (b<start)&~np.array([s[3] for s in spec])
    controls = np.isin(SINGLES,NEW[1:5])
    g = dict(field=np.flatnonzero(eligible),single=np.flatnonzero(eligible&(a==b)),
             historical=np.flatnonzero(historical),new=np.flatnonzero(eligible&~historical),
             controls=np.flatnonzero(controls[a]&controls[b]),own_pairs=np.flatnonzero(~eligible&(a!=b)),
             unrestricted=np.flatnonzero(np.arange(len(labels))!=start),random=np.array([len(labels)]))
    return labels+['random_direction'],spec,g


def confidence(p):
    return np.sign(p)*(rankdata(abs(p),method='average',axis=1)-.5)/p.shape[1]


def accumulate(y,p,labels,roster,spec,index,chunk=128):
    """Limit RAM to one block of mixed scores. The quota always applies to the whole fold."""
    if len(labels)!=len(y) or not set(labels)<=set(roster):
        raise ValueError('Unregistered chromosome')
    z = confidence(p)
    v = np.empty((len(roster),len(spec)+1))
    _,truth,record = existing.block(y,p[[index]])
    group = (np.array(roster)[:,None]==labels[None]).astype(float)
    n = group@truth
    for start in range(0,len(spec),chunk):
        subset = spec[start:start+chunk]
        scores = []
        for a,b,w,ranked in subset:
            source = z if ranked else p
            scores.append(w*source[a]+(1.-w)*source[b])
        loss,ref,_ = existing.block(y,np.stack(scores))
        np.testing.assert_equal(ref,truth)
        v[:,start:start+len(subset)] = group@loss[:,:-1]
        if start==0:
            v[:,-1] = group@loss[:,-1]
    np.testing.assert_allclose(n.sum()-v[:,index].sum(),record['signed'],atol=1.e-9)
    return v,n,record


def forecasts(root,pin):
    directory = root/'2026-12-19-systems-egf-priority'
    path = inventory(directory/'issued',pin,['predictions.npz'])['predictions.npz']
    note = json.loads((directory/'issued/issued.json').read_bytes())
    if (note['study']!=873 or note['key']!='join' or note['prior']!=issue.REFERENCE
            or note['code']!=issue.stamp() or note['plan']!=issue.PLAN or note['rank']!=issue.old.RANK
            or sorted(note['inputs'])!=list('0123')):
        raise ValueError('Unexpected priority receipt')
    with np.load(path) as f:
        axes = {k:f[k] for k in ('genes','chromosome','fold')}
        np.testing.assert_equal(f['series'],old.SERIES)
        np.testing.assert_equal(f['names'],issue.model.NAMES)
        np.testing.assert_equal(f['ids'],np.arange(19301))
        current = f['pred']
    parts = {k:issue.restore(directory,k,d,issue.stamp()) for k,d in note['inputs'].items()}
    np.testing.assert_equal(current,magnitude.earlier.assemble(parts,axes['fold'],len(NEW)))
    registered = root/'2026-12-19-systems-egf-program-transfer-test/scores/comparisons.json.gz'
    if digest(registered)!=PRIOR:
        raise ValueError('Changed historical comparison')
    pins = json.loads(gzip.decompress(registered.read_bytes()))['issued']
    assert pins[0]==issue.REFERENCE
    banks = [magnitude.verified(root,*args,receipt,axes)
             for args,receipt in zip(magnitude.ISSUES,pins,strict=True)]
    covariance,k = magnitude.earlier.verified(root/'2026-12-19-systems-egf-covariance',issue.base.REFERENCE)
    np.testing.assert_equal(k,axes['fold'])
    y,previous,chrom,split = existing.forecasts(root)
    np.testing.assert_equal(split,axes['fold'])
    np.testing.assert_equal(chrom,axes['chromosome'])
    return y,np.concatenate((previous,covariance,*banks,current)),chrom,split


def evaluate(dest,pin):
    if digest(REPO/'docs/repeat_systems_egf_priority_test_plan.md')!=PLAN:
        raise ValueError('Changed design')
    code = {k:digest(REPO/k) for k in CODE}
    names,spec,g = field()
    y,p,chrom,fold = forecasts(dest.parent,pin)
    folder = dest.parent/'2026-12-19-systems-egf-shortlist'
    if digest(folder/'comparisons.json.gz')!=PREVIOUS:
        raise ValueError('Prior shortlist changed')
    prior = json.loads(gzip.decompress((folder/'comparisons.json.gz').read_bytes()))
    by_name = {s:i for i,s in enumerate(names)}
    indices = [by_name[k] for k in existing.field()[0]]
    out = dest/'scores'
    out.mkdir()
    panels,records,summary,points,metrics = {},{},[],[],[]
    bank = []
    for j,key in enumerate(old.SERIES):
        resources()
        roster = sorted(set(chrom[np.isfinite(y[:,j])].tolist()))
        v,n = np.zeros((len(roster),len(names))),np.zeros(len(roster))
        notes = []
        for k in range(4):
            keep = (fold==k)&np.isfinite(y[:,j])
            vk,nk,note = accumulate(y[keep,j],p[:,keep,j],chrom[keep],roster,spec,by_name[NOMINEE])
            v += vk
            n += nk
            notes.append(note)
            metrics.append(dict(series=key,fold=k,**note))
        records[key] = dict(folds=notes,total={s:sum(r[s] for r in notes) for s in notes[0]})
        bank.append((roster,v,n))
        print('Counted',key,records[key]['total'],flush=True)
    for endpoint,cols in old.PANELS.items():
        resources()
        roster = sorted(set().union(*(bank[j][0] for j in cols)))
        v = np.zeros((len(cols),len(roster),len(names)))
        n = np.zeros(v.shape[:2])
        for i,j in enumerate(cols):
            positions = [roster.index(c) for c in bank[j][0]]
            v[i,positions],n[i,positions] = bank[j][1:]
        path = folder/(endpoint+'.npz')
        assert digest(path)==prior['panels'][endpoint]['totals']
        with np.load(path) as past:
            np.testing.assert_equal(roster,past['chromosome'])
            np.testing.assert_allclose(n,past['counts'],rtol=0,atol=1.e-9)
            np.testing.assert_allclose(v[:,:,indices],past['values'],rtol=0,atol=1.e-9)
        file = out/(endpoint+'.npz')
        np.savez_compressed(file,values=v,counts=n,chromosome=roster)
        recalls = 1.-old.points(v,n)
        ranks = np.argsort(-recalls,kind='stable').argsort()+1
        scores = [dict(name=s,rank=int(ranks[i]),signed_recall=float(recalls[i])) for i,s in enumerate(names)]
        points.extend(dict(endpoint=endpoint,**r) for r in scores)
        panel = panels[endpoint] = dict(runs={},totals=digest(file),chromosomes=roster,scores=scores)
        for draws in old.DRAWS:
            rows = compare(v,n,names,len(SINGLES),{NOMINEE:g},draws,637)[NOMINEE]
            magnitude.earlier.audit(v,n,names,rows,g,draws)
            panel['runs'][str(draws)] = rows
            for row in rows:
                flat = dict(endpoint=endpoint,**row)
                omissions = flat.pop('omissions')
                summary.append(dict(**flat,omission_min=min(omissions),omission_positive=sum(x>0 for x in omissions)))
                if row['comparison']=='field':
                    print(endpoint,draws,row['winner'],100*row['gain'],flush=True)
    decisions = old.decisions(panels)
    for key,passed in decisions.items():
        rows = [r for r in summary if r['model']+'/'+r['comparison']==key]
        assert magnitude.passes(rows,'97_5')==passed
    assert code=={k:digest(REPO/k) for k in CODE}
    entry = dict(study=874,plan=PLAN,code=code,issued=pin,prior=PRIOR,previous=PREVIOUS,seed=637,
                 names=names,records=records,panels=panels,decisions=decisions,groups={k:v.tolist() for k,v in g.items()},
                 summary=old.save_table(out/'summary.csv',summary),metrics=old.save_table(out/'metrics.csv',metrics),
                 points=old.save_table(out/'points.csv',points))
    path = out/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(entry,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print('Saved',digest(path),flush=True)


if __name__=='__main__':
    evaluate(Path(sys.argv[1]).resolve(),sys.argv[2])
