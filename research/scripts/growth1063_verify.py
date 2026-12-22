"""Independent finite differences, forecasts, selection, omissions and intervals for 1063."""
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scripts import growth1063_score as score
from scripts.growth1063_score import fit
from scripts import growth1046_verify as network
from scripts import systems_growth_recovery_verify as v

LOCK = 'd4cbbcf1fbc0d4c3714ecd49454c0733eb54870d6d2da692066355baa1714b58'


def recover(q,t,ok,weights):
    def forward(amount):
        block = t.copy()
        block[...,6:] *= amount
        return np.mean([network.forward(q,block,ok,state,'full') for state in weights],0)*10.
    def difference(at):
        return (forward(at+.00005)-forward(at-.00005))/.0001
    return np.column_stack([forward(k) for k in [-1,0,1,1.5]]+[difference(k) for k in [0,1]])


def reconstruct(a,h,c,signal):
    negative,neutral,one,large,d0,d1 = signal.T
    covered = neutral-h
    raw = one-neutral
    delta = covered+raw
    return np.column_stack([a+covered,a+raw,a+(one-negative)/2,a+delta+d0/2,a+delta+d1,
                            a+delta*1.5,a+large-h,a+delta-d1/2,c+d1/2,a+delta+d1/2])


def reproduce(root,site,weights):
    h = fit.source(fit.graph.OUT,fit.common.prev.PRIOR,site+'.npz')
    anchor = fit.source(fit.common.OUT,fit.PARENT,site+'.npz')
    np.testing.assert_array_equal(anchor['ids'],h['ids'])
    history = np.column_stack([anchor['values'][:,9],anchor['history'][:,1],h['values'][:,0]])
    recovered = []
    for j in range(0,len(h['ids']),128):
        indices = h['indices'][j:j+128]
        recovered.append(recover(h['query'][j:j+128],h['donor'][indices],indices>=0,weights))
    signal = np.vstack(recovered)
    prediction = reconstruct(history[:,2],h['raw'][:,0],history[:,0],signal)
    with np.load(root/(site+'.npz')) as f:
        np.testing.assert_array_equal(f['ids'],h['ids'])
        np.testing.assert_array_equal(f['history'],history)
        a,b = (float(np.max(abs(f[name]-x))) for name,x in [('values',prediction),('signal',signal)])
        assert max(a,b)<2.e-8
        return dict(forecast=a,sensitivity=b),np.column_stack([f['values'],history])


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
    with np.load(v.checked(score.previous.OUT/path,previous['files'][path])) as f:
        np.testing.assert_array_equal(f['omissions'],tags)
        v.near(f['sampled'][:,-1],values[:,45])
        ref_values = f['sampled'][:,[-1]]
        prior = ref_values+np.minimum(0.,f['gains'][:,:2])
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
        for j,k in enumerate(f['groups']):
            row = ref['groups'][k]
            if j<5:
                ids = f['winners'][:,j]
                assert np.all((ids>=-2)&(ids<45))
                keep = ids<0
                if j==4:
                    assert not keep.any()
                if j in (2,3):
                    assert keep.all()
                v.near(targets[:,j],np.where(keep,prior[:,j%2],values[np.arange(len(ids)),ids]))
                who = ids[0]
                expected = names[who] if who>=0 else ('uniform1057' if who==-2 else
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
    weights = []
    for seed in [1046,2046,3046]:
        state = fit.source(fit.graph.OUT,fit.common.prev.PRIOR,f'weights{seed}.npz')
        weights.append({k:v.astype(float) for k,v in state.items() if k!='trace'})
    checks,panels = {},{}
    for site in ('FF','FG'):
        checks[site],p = reproduce(root,site,weights)
        print(site,checks[site],flush=True)
        r = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        n = r.pair.map(r.groupby('pair').line.nunique()).to_numpy()
        for view,mask in [('date',n>0),('experiment',n>0),('single',n==1),('multiple',n>1)]:
            k = site+'_'+view
            panels[k] = replay(root,k,r[mask],y[mask],p[mask],report,previous)
    primary = [report['panels'][key]['groups'] for key in ('FF_date','FG_date')]
    ok = all(min(g[k]['worst_deletion'],g[k]['ci']['0.975'][0])>0 for g in primary for k in ['all','matched'])
    attribution = ok and all(g[k]['fixed_ci']['0.975'][0]>0 for g in primary for k in
                             ['unshrunk1052','nonlinear1063','uniform1063'])
    assert ok==report['passed'] and attribution==report['attribution']
    fit.write(root/'verification.json',dict(study=1063,issued=pin,scores=scores,checks=checks,panels=panels))


if __name__=='__main__':
    verify(Path(sys.argv[1]),*sys.argv[2:])
