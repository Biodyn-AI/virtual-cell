"""881 independent replay. Only study 877's separate raw-data reviewer is shared."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scripts import systems_growth_recovery_verify as v

ROOT = v.ROOT/'analyses/2026-12-19-systems-growth-transport'
DEST = ROOT.with_name(ROOT.name+'-test')
ISSUED = '713ee9c94d4d9c81227e7533e8138cad3523d0b86ed1fd96ce9d1a21cac81eb8'
SCORED = '7b42e9f7c01f0fe6bc961aee2a418726fa48eb5cd6d06a34d12df6063fcf89c9'
GROUPS = ['all','singles','historical','previous','all245']
LEADERS = ['previous_winner','expanded_winner','date_previous_winner','date_expanded_winner']


def mass(weights,p,site):
    if not np.all((0<=p)&(p<=1)):
        raise ValueError('Bad probabilities')
    odds = p/np.maximum(1.-p,1.e-12)
    tilted = weights*np.sqrt(np.clip(odds,1/16,16))
    for lab in np.unique(site):
        ix = site==lab
        tilted[ix] *= .5/tilted[ix].sum()
    return tilted


def training(path):
    def roster(phase):
        return pd.concat([pd.read_csv(v.original('nci_unmeasured_issued',phase+'/'+s+'_roster.csv.gz')).assign(site=s)
                          for s in ('FF','FG')],ignore_index=True)
    dev,held = roster('development'),roster('held')
    split = [int.from_bytes(hashlib.sha256(('880:'+k).encode()).digest()[:8],'big')%5
             for k in pd.concat([dev.pair,held.pair])]
    weights = .5/(dev.groupby('site').pair.transform('nunique')*dev.groupby(['site','pair']).pair.transform('size'))
    with np.load(path) as z:
        np.testing.assert_array_equal(z['ids'],dev.center)
        np.testing.assert_array_equal(z['site'],dev.site)
        np.testing.assert_array_equal(z['folds'],split)
        np.testing.assert_array_equal(z['single'],held.groupby(['site','pair']).line.transform('nunique')==1)
        return max(v.near(z['uniform'],weights),
                   v.near(z['sparse'],mass(weights.to_numpy(),z['ps'],z['site'])),
                   v.near(z['dense'],mass(weights.to_numpy(),z['pd_multi'],z['site'])))


def fields(members):
    earlier = [np.asarray([i for i,m in enumerate(members) if max(m)<k]) for k in (240,245)]
    previous = np.asarray([i for i,m in enumerate(members) if max(m)<244 or m==(244,)])
    return [np.arange(len(members)-1),np.arange(254),earlier[0],previous,earlier[1]]


def reselect(pair,y,p,w,members,groups,winners):
    # Reconstruct the errors from signed residuals. Subtract the nominee
    # before weighting, independently of the direct estimation of pair means.
    for j,g in enumerate(groups):
        assert np.isin(winners[:,j],g).all()
    points = np.empty(len(members))
    best = np.full(winners.shape,np.inf)
    selected = np.full_like(best,np.nan)
    residual = p-y[:,None]
    left,right = np.array([(min(m),max(m)) for m in members]).T
    for start in range(0,len(members),300):
        stop = min(start+300,len(members))
        part = slice(start,stop)
        error = .5*abs(residual[:,left[part]]+residual[:,right[part]])
        points[part] = v.pair_average(error,pair)
        gain = w@(error-abs(residual[:,[-1]]))
        local = [g[(g>=start)&(g<stop)]-start for g in groups]
        best = np.minimum(best,v.minima(gain,local))
        a,b = np.where((winners>=start)&(winners<stop))
        selected[a,b] = gain[a,winners[a,b]-start]
    v.near(best,selected)
    return points,best


def replay(key,r,y,p,labels,scores,prior,date):
    report = scores['panels'][key]
    with np.load(v.checked(DEST/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members = v.field(labels)
    groups = fields(members)
    assert names==saved['names'].tolist() and len(names)==32386
    assert [len(g) for g in groups]==[32385,254,28920,29891,30135]
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,deleted = v.deletions(r,third)
    nd = len(tags)
    assert tags==saved['omissions'].tolist()
    w = np.empty((nd+2048,len(y)))
    w[:nd] = deleted
    del deleted
    used = nd
    for b in v.sampling(r,third,2048):
        w[used:used+len(b)] = b
        used += len(b)
    w = w[:used]
    points,best = reselect(r.pair,y,p,w,members,groups,saved['winners'])
    point_gap = v.near(points,saved['mae'])
    with np.load(v.checked(v.OUT/'scores'/(key+'.npz'),prior['files'][key+'.npz'])) as z:
        previous = pd.Series(points,index=names).iloc[groups[3]]
        assert len(z['mae'])==len(previous)
        prior_gap = v.near(z['mae'],previous.loc[z['names']])
    # A previous-name tie can occur when an equal pair reproduces recovery.
    # Require the fixed methods to match the actual stored full-view winners.
    leaders = saved['winners'][0,[3,0]].tolist()
    if key.endswith('date'):
        date.extend(leaders)
        rival = p[:,members[leaders[0]]].mean(axis=1)
        difference = pd.Series(abs(y-rival)-abs(y-p[:,-1])).groupby(r.pair.to_numpy()).mean()
        counts = r.groupby('pair').line.nunique()
        for k,mask in [('single',counts==1),('multiple',counts>1)]:
            a = report['contributions'][k]
            assert a['pairs']==mask.sum() and a['wells']==r.pair.isin(mask[mask].index).sum()
            v.near(a['gain'],difference[mask].mean())
            v.near(a['contribution'],difference[mask].sum()/len(counts))
    fixed = leaders+date+[labels.index('nci'),244]+list(range(245,254))
    keys = GROUPS+LEADERS+['nci','recovery']+labels[245:254]
    assert keys==list(report['groups'])==saved['groups'].tolist()
    error = np.column_stack([abs(y-p[:,members[i]].mean(1)) for i in fixed+[-1]])
    short = w@error
    del w
    joint = np.column_stack([best,short[:,:-1]-short[:,[-1]]])
    gap = v.near(joint,saved['gains'])
    long = np.vstack([b@error for b in v.sampling(r,third,32768)])
    contrast = long[:,:-1]-long[:,[-1]]
    fixed_gap = v.near(contrast,saved['fixed_draws'])
    assert report['draws']==used-nd and report['fixed_draws']==len(long)
    assert report['wells']==len(r) and report['pairs']==r.pair.nunique()
    assert report['rank']==1+int((saved['mae'][:-1]<saved['mae'][-1]).sum())
    v.near(report['mae'],points[-1])
    for j,(k,i) in enumerate(zip(keys,[*saved['winners'][0],*fixed],strict=True)):
        info = report['groups'][k]
        assert info['winner']==names[i]
        v.near([info['mae'],info['gain'],info['pct'],info['worst_deletion']],
               [points[i],joint[0,j],100*joint[0,j]/points[i],joint[1:nd,j].min()])
        assert info['negative']==int((saved['gains'][1:nd,j]<=0).sum())
        v.limits(info['ci'],joint[nd:,j])
        if j>=len(groups):
            v.limits(info['fixed_ci'],contrast[:,j-len(groups)])
    print('Replayed',key,flush=True)
    return dict(point_gap=point_gap,prior_gap=prior_gap,contrast_gap=gap,fixed_gap=fixed_gap,
                draws=used-nd,fixed_draws=len(long),omissions=nd-1)


def main(issue_pin,score_pin):
    if not __debug__:
        raise ValueError('Assertions required')
    v.checked(Path(v.__file__),'4d83c1a75611bb816071d067abef61a09903a27130f53e6d79c8571690f50e04')
    scores = json.loads(v.checked(DEST/'scores/summary.json',score_pin).read_text())
    issued = json.loads(v.checked(ROOT/'issued/issued.json',issue_pin).read_text())
    parent = json.loads(v.checked(v.OUT/'issued/issued.json',ISSUED).read_text())
    prior = json.loads(v.checked(v.OUT/'scores/summary.json',SCORED).read_text())
    assert issued['study']==880 and scores['study']==881 and scores['issued']==issue_pin
    assert issued['parent']==scores['parent']==ISSUED and scores['previous']==SCORED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    for stem,receipt in [('systems_growth_transport',issued),('systems_growth_transport_test',scores)]:
        v.checked(Path('scripts/'+stem+'.py'),receipt['code'])
        v.checked(Path('docs/repeat_'+stem+'_plan.md'),receipt['plan'])
    verified = {k:v.checked(ROOT/'issued'/k,h) for k,h in issued['files'].items()}
    training_gap = training(verified['training.npz'])
    results = {}
    for site,n in [('FG',3960),('FF',11187)]:
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        files = [v.original('nci_vote_historical',site+'_issued.npz'),
                 v.checked(v.OUT/'issued'/(site+'.npz'),parent['files'][site+'.npz']),verified[site+'.npz']]
        labels,parts = [],[]
        for file in files:
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.center)
                parts.append(z['values'])
                labels.extend(z['names'].tolist())
        p = np.column_stack(parts)
        assert p.shape==(n,255) and labels[-1]=='transport'
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        v.near(p[:,247],np.where(single,p[:,245],p[:,246]))
        v.near(p[:,249],np.where(single,p[:,246],p[:,245]))
        v.near(p[:,251:]*20,13*p[:,[248,249,250,247]]+4*p[:,[242]]+3*p[:,[240]])
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        date = []
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(n,bool))
            results[key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,prior,date)
    def both(*keys):
        panels = [scores['panels'][s+'_date']['groups'][k] for s in ('FG','FF') for k in keys]
        return all(g['ci']['0.975'][0]>0 and g['negative']==0 for g in panels)
    passed = dict(all=both('all'),tilt=both('uniform_blend880','reverse_blend880'),
                  auxiliary=both('median_blend880'))
    assert passed==scores['passed']
    record = dict(study=881,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  weight_gap=training_gap,reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (DEST/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
