"""Independent 1071 scoreboard replay. Forecast reconstruction is a separate check."""
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scripts import growth1071_score as score
from scripts.growth1071_score import fit
from scripts import systems_growth_recovery_verify as v

LOCK = '0dde99884902b91563f033188b733bc293e79245e41c8233bb736259314ae2b5'


def history(z):
    return np.column_stack([z['values'][:,9],z['history'][:,0],z['history'][:,1]])


def check_ids(ids,old,tangent,fresh,targets):
    """Distinguish the old field winner (-1) from the restored nominee (-2)."""
    assert ids.shape==targets.shape and ((ids>=-2)&(ids<fresh.shape[1])).all()
    assert (ids[:,2:4]<0).all() and (ids[:,4]>=0).all()
    for j,codes in enumerate(ids.T):
        selected = np.where(codes==-1,old[:,j%2],tangent)
        use = codes>=0
        selected[use] = fresh[use,codes[use]]
        v.near(targets[:,j],selected)


def replay(root,key,r,y,p,report,previous):
    ref = report['panels'][key]
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = v.deletions(r,tag)
    nd = len(tags)
    ctrl = [a for a in p[:,:9].T]
    names = fit.NAMES[:9]
    for i,j in combinations(range(9),2):
        names.append(fit.NAMES[i]+'+'+fit.NAMES[j])
        ctrl.append((p[:,i]+p[:,j])/2.)
    errors = abs(np.column_stack([*ctrl,*p[:,10:].T,p[:,9]])-y[:,None])
    v.near(v.pair_average(errors,r.pair)[-1],ref['mae'])
    values = np.vstack([w@errors,*(block@errors for block in v.sampling(r,tag,2048))])
    individual = np.r_[0:9,45:48]
    fixed = errors[:,individual]-errors[:,[-1]]
    long = np.vstack([block@fixed for block in v.sampling(r,tag,32768)])
    path = key+'.npz'
    with np.load(v.checked(score.PRIOR/'scores'/path,previous['files'][path])) as f:
        np.testing.assert_array_equal(f['omissions'],tags)
        v.near(f['sampled'][:,-1],values[:,45])
        ref_values = f['sampled'][:,[-1]]
        archived = ref_values+f['gains'][:,:2]
        prior = np.minimum(ref_values,archived)
    fresh = values[:,:45].min(1)
    group = np.column_stack([np.minimum(prior,fresh[:,None]),prior,fresh])
    targets = np.column_stack([group,values[:,individual]])
    d = targets-values[:,[-1]]
    assert ref['wells']==len(r) and ref['pairs']==r.pair.nunique() and ref['first']==(d[0,0]>0)
    assert (ref['omissions'],ref['draws'],ref['fixed_draws'])==(nd-1,len(values)-nd,len(long))
    with np.load(v.checked(root/'scores'/path,report['files'][path])) as f:
        np.testing.assert_array_equal(f['names'],names)
        np.testing.assert_array_equal(f['omissions'],tags)
        np.testing.assert_array_equal(f['groups'],score.previous.FIELDS+score.FIXED)
        gap = max(v.near(f['sampled'],values),v.near(f['gains'],d),v.near(f['fixed_draws'],long))
        check_ids(f['winners'],archived,ref_values[:,0],values[:,:45],group)
        assert set(ref['screen'])==set(names)
        for j,k in enumerate(f['groups']):
            row = ref['groups'][k]
            if j<5:
                ids = f['winners'][:,j]
                who = ids[0]
                expected = names[who] if who>=0 else ('tangent1063' if who==-2 else
                         previous['panels'][key]['groups'][score.previous.FIELDS[j%2]]['winner'])
                assert row['winner']==expected
            else:
                assert row['winner']==k
                v.limits(row['fixed_ci'],long[:,j-5])
            v.near([row['gain'],row['mae'],row['pct'],row['worst_deletion']],
                   [d[0,j],targets[0,j],100.*d[0,j]/targets[0,j],d[1:nd,j].min()])
            assert row['negative']==(d[1:nd,j]<=0.).sum()
            v.limits(row['ci'],d[nd:,j])
        for j,name in enumerate(names):
            desc = ref['screen'][name]
            v.near(desc['mae'],values[0,j])
            for i,k in enumerate(['prior','prior_matched']):
                row = desc[k]
                g = prior[:,i]-values[:,j]
                v.near([row['gain'],row['worst_deletion']],[g[0],g[1:nd].min()])
                assert row['negative']==(g[1:nd]<=0.).sum()
                v.limits(row['ci'],g[nd:])
    print(key,gap,flush=True)
    return gap


def verify(root,pin,scores):
    previous = score.authenticate(root,pin,LOCK)
    report = json.loads(v.checked(root/'scores/summary.json',scores).read_text())
    assert report['issued']==pin and report['prior']==score.SCORES and report['lock']==LOCK
    assert report['study']==1071 and report['outcomes']==v.PINS['nci_unmeasured_scored']
    receipt = json.loads(v.checked(Path('results/growth1063_issued.json'),fit.PARENT).read_text())
    checks,panels = {},{}
    for site in ('FF','FG'):
        r = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        file = site+'.npz'
        with np.load(v.checked(score.PRIOR/file,receipt['files'][file])) as old:
            np.testing.assert_array_equal(old['ids'],r.center)
            anchor = history(old)
        with np.load(root/file) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            np.testing.assert_array_equal(z['names'],fit.NAMES)
            checks[site] = dict(history=v.near(z['history'],anchor))
            p = np.column_stack([z['values'],anchor])
            assert p.shape==(len(r),13) and np.isfinite(p).all()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        n = r.pair.map(r.groupby('pair').line.nunique()).to_numpy()
        for view,mask in [('date',n>0),('experiment',n>0),('single',n==1),('multiple',n>1)]:
            k = site+'_'+view
            panels[k] = replay(root,k,r[mask],y[mask],p[mask],report,previous)
    assert set(report['panels'])==set(panels)
    assert set(report['files'])=={k+'.npz' for k in panels}
    primary = [report['panels'][key]['groups'] for key in ('FF_date','FG_date')]
    ok = all(min(g[k]['worst_deletion'],g[k]['ci']['0.975'][0])>0 for g in primary for k in ['all','matched'])
    attribution = ok and all(g[k]['fixed_ci']['0.975'][0]>0 for g in primary for k in fit.NAMES[:3])
    assert ok==report['passed'] and attribution==report['attribution']
    fit.write(root/'verification.json',dict(study=1071,issued=pin,scores=scores,checks=checks,panels=panels))


if __name__=='__main__':
    verify(Path(sys.argv[1]),*sys.argv[2:])
