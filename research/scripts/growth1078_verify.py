"""1078. Independent replay of crossed draws, restored 1071, controls and each fixed contrast."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts import growth1078_score as score
from scripts.growth1078_score import fit
from scripts import systems_growth_recovery_verify as v

LOCK = '0c379cd03d0fe2777559e27cfcef3c4a5be73f63c6f8c337cace4b67d585a4bc'
SCORED = '9404f9fa16d8936b585c9fd530e972247b833cefc85b99a9f87a18c923f67dad'


def losses(p,h,y):
    i,j = np.triu_indices(13,k=1)
    names = fit.NAMES[:13]+[fit.NAMES[a]+'+'+fit.NAMES[b] for a,b in zip(i,j,strict=True)]
    return names,abs(np.column_stack([p[:,:13],(p[:,i]+p[:,j])/2,h,p[:,13]])-y[:,None])


def fixed(values):
    return values[:,np.r_[0:13,91:96,9,11]]-values[:,[96]*18+[8,10]]


def contrasts(values,previous):
    old = np.column_stack([np.minimum(values[:,91],q) for q in previous.T])
    new = np.min(values[:,:91],axis=1)
    x = np.column_stack([np.minimum(old[:,0],new),np.minimum(old[:,1],new),old,new])
    diffs = fixed(values)
    return x,diffs,np.column_stack([x-values[:,[-1]],diffs])


def validate(row,gain,count):
    v.near([row['gain'],row['worst_deletion']],[gain[0],gain[1:count].min()])
    assert row['negative']==int((gain[1:count]<=0.).sum())
    v.limits(row['ci'],gain[count:])


def replay(root,key,rows,labels,error,record,prior):
    report = record['panels'][key]
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = v.deletions(rows,tag)
    nd = len(tags)
    vals = np.vstack([w@error,*(z@error for z in v.sampling(rows,tag,2048))])
    del w
    v.near(v.pair_average(error,rows.pair),vals[0])
    diff = fixed(error)
    ref = np.vstack([z@diff for z in v.sampling(rows,tag,32768)])
    name = key+'.npz'
    with np.load(v.checked(fit.PRIOR/'scores'/name,prior['files'][name])) as f:
        np.testing.assert_array_equal(f['omissions'],tags)
        v.near(f['sampled'][:,-1],vals[:,91])
        old = f['sampled'][:,[-1]]+f['gains'][:,:2]
    targets,_,gains = contrasts(vals,old)
    assert report['draws']==len(vals)-nd and report['fixed_draws']==len(ref)
    assert report['wells']==len(rows) and report['pairs']==rows.pair.nunique() and report['omissions']==nd-1
    v.near(report['mae'],vals[0,-1])
    keys = ['all','matched','prior','prior_matched','controls',*fit.NAMES[:13],*fit.HISTORY,
            'aligned_transfer','blend_transfer']
    assert list(report['groups'])==keys and list(report['screen'])==labels
    with np.load(v.checked(root/'scores'/name,record['files'][name])) as f:
        np.testing.assert_array_equal(f['groups'],keys)
        np.testing.assert_array_equal(f['names'],labels)
        np.testing.assert_array_equal(f['omissions'],tags)
        gap = max(v.near(f['sampled'],vals),v.near(f['fixed_draws'],ref),v.near(f['gains'],gains))
    winner = labels[vals[0,:91].argmin()]
    previous = [prior['panels'][key]['groups'][s]['winner'] if old[0,i]<=vals[0,91] else 'profile1071'
                for i,s in enumerate(keys[:2])]
    expected = [winner if targets[0,4]<targets[0,2+i] else label for i,label in enumerate(previous)]
    expected += [*previous,winner,*fit.NAMES[:13],*fit.HISTORY,fit.NAMES[9],fit.NAMES[11]]
    for j,k in enumerate(keys):
        row = report['groups'][k]
        assert row['winner']==expected[j]
        actual = vals[0,{'aligned_transfer':8,'blend_transfer':10}.get(k,-1)]
        other = actual+gains[0,j]
        v.near([actual,other,100.*(1.-actual/other)],[row['candidate'],row['mae'],row['pct']])
        validate(row,gains[:,j],nd)
        if j>=5:
            v.limits(row['fixed_ci'],ref[:,j-5])
    for j,k in enumerate(labels):
        entry = report['screen'][k]
        v.near(entry['mae'],vals[0,j])
        for i,group in enumerate(['prior','prior_matched']):
            validate(entry[group],targets[:,2+i]-vals[:,j],nd)
    print(key,gap,flush=True)
    return gap


def verify(root):
    prior = score.authenticate(root,LOCK)
    record = json.loads(v.checked(root/'scores/summary.json',SCORED).read_text())
    assert record['issued']==score.ISSUED and record['prior']==score.PAST and record['lock']==LOCK
    assert record['study']==1078 and record['outcomes']==prior['outcomes']
    checks = {}
    for site in ('FF','FG'):
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as f:
            np.testing.assert_array_equal(f['ids'],rows.center)
            y = f['values']
        with np.load(root/(site+'.npz')) as f:
            np.testing.assert_array_equal(f['ids'],rows.center)
            np.testing.assert_array_equal(f['names'],fit.NAMES)
            labels,error = losses(f['values'],f['history'],y)
        n = rows.pair.map(rows.groupby('pair').line.nunique()).to_numpy()
        for view,mask in [('date',n>0),('experiment',n>0),('single',n==1),('multiple',n>1)]:
            k = site+'_'+view
            checks[k] = replay(root,k,rows[mask],labels,error[mask],record,prior)
    assert set(checks)==set(record['panels'])
    primary = [record['panels'][s+'_date']['groups'] for s in ('FF','FG')]
    ok = all(g[k]['worst_deletion']>0 and g[k]['ci']['0.975'][0]>0
             for g in primary for k in ('matched','all'))
    evidence = ok and all(g[k]['worst_deletion']>0 and g[k]['fixed_ci']['0.975'][0]>0
                          for g in primary for k in fit.NAMES[:3])
    assert record['passed']==ok and record['attribution']==evidence
    fit.write(root/'verification.json',dict(study=1078,issued=score.ISSUED,scores=SCORED,
                                            panels=checks,passed=ok,attribution=evidence))


if __name__=='__main__':
    verify(Path(sys.argv[1]))
