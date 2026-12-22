"""885 independent replay of source control alignments, scores, field selection and deletions."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scripts import systems_growth_transport_verify as prior

v = prior.v
OUT = v.ROOT/'analyses/2026-12-19-systems-growth-context'
PARENT = 'b6f22ac9bd4ad6594e8483d6fbca5d4c71443012fd99590eb2862e30bbd6278c'
SCORE = '66be6ad88d394540a021c8f9deff8a0f96eded593058ffa9472f2b824dfe30f8'
KEYS = ['all','singles','previous','all255','matched']


def groups(members):
    access = {255,257,259,261,262}
    previous = [i for i,m in enumerate(members) if max(m)<254 or m==(254,)]
    return [np.arange(len(members)-1),np.arange(263),np.asarray(previous),
            np.array([i for i,m in enumerate(members) if max(m)<255]),
            np.array([i for i,m in enumerate(members) if set(m)<=access])]


def translated(g,refs):
    c,z = np.sqrt(refs[:,1]*refs[:,2]).T
    dest,zero = refs[:,0].T
    absolute = np.where(g<0,z*(1+g/100),z+(c-z)*(g/100))
    estimate = np.where(absolute<zero,absolute/zero-1,(absolute-zero)/(dest-zero))*100
    return np.clip(estimate,g-60,g+60)


def references(file):
    """Repeat the join relationally, without using the issuer's factorized role IDs."""
    with np.load(file) as z:
        ids = z['ids']
        refs = z['refs']
        packed = z['features']
    assert len(ids)==len(np.unique(ids))==62017 and refs.shape==(62017,3,2)
    assert np.isfinite(refs).all() and (refs[:,:,0]>refs[:,:,1]).all() and (refs[:,:,1]>0).all()
    meta = pd.read_pickle(v.original('nci_unmeasured_issued','meta.pkl'))
    fields = ['site','experiment','line','first','lot1','a','au']
    roles = [meta.loc[ids,fields],meta.loc[ids,['site','experiment','line','second','lot2','b','bu']].set_axis(fields,axis=1)]
    wanted = pd.concat(roles).drop_duplicates()
    eligible = meta.loc[meta.second.isna(),fields].assign(record=lambda d:d.index)
    linked = eligible.merge(wanted,on=fields,how='inner',validate='many_to_one')
    needed = set(ids)|set(linked.record)
    assert len(needed)==len(ids)+len(linked)
    del meta,eligible
    raw = v.original('nci_unmeasured_issued','original/source/ComboDrugGrowth_Nov2017.zip')
    cols = ['CONTROLVALUE','TZVALUE']
    signals = pd.read_csv(raw,usecols=cols,skiprows=lambda line:line!=0 and (line-1 not in needed))
    signals = signals[cols].set_axis(sorted(needed))
    center = signals.loc[ids].to_numpy()
    singles = linked.join(signals,on='record').groupby(fields,observed=True)[cols].median()
    rebuilt = np.stack([center,*[singles.reindex(pd.MultiIndex.from_frame(r)).to_numpy() for r in roles]],axis=1)
    gap = v.near(refs,rebuilt)
    v.near(packed[:,:2],np.log(center))
    return ids,refs,gap


def replay(key,r,y,p,labels,scores,previous,shared):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members = v.field(labels)
    roster = groups(members)
    assert len(names)==34717 and names==saved['names'].tolist()
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,deleted = v.deletions(r,third)
    nd = len(tags)
    assert tags==saved['omissions'].tolist()
    w = np.empty((nd+2048,len(y)))
    w[:nd] = deleted
    del deleted
    count = nd
    for b in v.sampling(r,third,2048):
        w[count:count+len(b)] = b
        count += len(b)
    w = w[:count]
    points,best = prior.reselect(r.pair,y,p,w,members,roster,saved['winners'])
    point_gap = v.near(points,saved['mae'])
    old_file = prior.DEST/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[2]]
        assert len(f['mae'])==len(old_points)==32386
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[2,0]].tolist()+[names.index('recovery+uniform_blend880'),
             names.index('nci'),244,251]+list(range(255,263))
    keys = KEYS+['previous_winner','expanded_winner','anchor','nci','recovery','uniform_blend880']+labels[255:263]
    assert keys==list(report['groups'])==saved['groups'].tolist()
    def errors(ids):
        return np.column_stack([abs(y-p[:,members[i]].mean(1)) for i in ids])
    error = errors(fixed+[-1])
    if key.endswith('date'):
        difference = pd.Series(error[:,2]-error[:,-1]).groupby(r.pair.to_numpy()).mean()
        counts = r.groupby('pair').line.nunique()
        for k,mask in [('single',counts==1),('multiple',counts>1)]:
            x = report['contributions'][k]
            assert x['pairs']==mask.sum() and x['wells']==r.pair.isin(mask[mask].index).sum()
            v.near([x['gain'],x['contribution']],[difference[mask].mean(),difference[mask].sum()/len(counts)])
    short = w@error
    joint = np.column_stack([best,short[:,:-1]-short[:,[-1]]])
    gap = v.near(joint,saved['gains'])
    # Additional comparisons selected retrospectively. Never use these for a pass.
    options = sorted(set(shared)|{names.index('on885+off885')}|set(range(255,264)))
    vs_prior = best[:,[2]]-w@(errors(options)-error[:,[-1]])
    extra = {names[i]:dict(mae=points[i],**v.descriptive(vs_prior[:,j],nd)) for j,i in enumerate(options)}
    del w
    long = np.vstack([b@error for b in v.sampling(r,third,32768)])
    contrast = long[:,:-1]-long[:,[-1]]
    fixed_gap = v.near(contrast,saved['fixed_draws'])
    assert report['draws']==count-nd and report['fixed_draws']==len(long)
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
        if j>=len(roster):
            v.limits(info['fixed_ci'],contrast[:,j-len(roster)])
    print('Replayed',key,flush=True)
    return dict(point_gap=point_gap,prior_gap=prior_gap,contrast_gap=gap,fixed_gap=fixed_gap,
                draws=count-nd,fixed_draws=len(long),omissions=nd-1,secondary=extra)


def main(issue_pin,score_pin):
    if not __debug__:
        raise ValueError('Assertions required')
    v.checked(Path(prior.__file__),'156f5e0d29f7be660147529719c992364c4375d60abcdefb29749db317233b5b')
    v.checked(Path(v.__file__),'4d83c1a75611bb816071d067abef61a09903a27130f53e6d79c8571690f50e04')
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issued = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    previous = json.loads(v.checked(prior.DEST/'scores/summary.json',SCORE).read_text())
    parent = json.loads(v.checked(prior.ROOT/'issued/issued.json',PARENT).read_text())
    ancestor = json.loads(v.checked(v.OUT/'issued/issued.json',prior.ISSUED).read_text())
    assert issued['study']==scores['study']==885 and scores['issued']==issue_pin
    assert issued['parent']==PARENT and scores['previous']==SCORE and previous['issued']==PARENT
    assert parent['parent']==prior.ISSUED and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_context.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_context_score.py'),scores['code'])
    v.checked(Path('docs/repeat_systems_growth_context_plan.md'),issued['plan'])
    verified = {k:v.checked(OUT/'issued'/k,h) for k,h in issued['files'].items()}
    ids,refs,reference_gap = references(verified['controls.npz'])
    point,limit = [],[]
    for s in ('FF','FG'):
        key = s+'_date'
        with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
            point.append(f['mae'])
            names = f['names'].tolist()
        limit.append(scores['panels'][key]['groups']['previous']['mae'])
    shared = v.common_points(*point,*limit)
    print('References replayed. Secondary joint point improvements',len(shared),flush=True)
    results = {}
    for site,n in [('FG',3960),('FF',11187)]:
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        files = [v.original('nci_vote_historical',site+'_issued.npz'),
                 v.checked(v.OUT/'issued'/(site+'.npz'),ancestor['files'][site+'.npz']),
                 v.checked(prior.ROOT/'issued'/(site+'.npz'),parent['files'][site+'.npz']),verified[site+'.npz']]
        labels,parts = [],[]
        for file in files:
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.center)
                parts.append(z['values'])
                labels.extend(z['names'].tolist())
        p = np.column_stack(parts)
        assert p.shape==(n,264) and labels[-1]=='context885'
        match = pd.Index(ids).get_indexer(rows.center)
        assert match.min()>=0
        anchor = p[:,[244,251]].mean(1)
        v.near(p[:,262],translated(anchor,refs[match]))
        v.near(4*(p[:,263]-anchor),3*(p[:,255]-p[:,256]))
        v.near(4*(p[:,261]-anchor),3*(p[:,259]-p[:,260]))
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(n,bool))
            results[key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,previous,shared)
    passed = {k:all(g['ci']['0.975'][0]>0 and g['negative']==0
                    for g in (scores['panels'][s+'_date']['groups'][k] for s in ('FG','FF')))
              for k in ('all','anchor','levels885')}
    assert passed==scores['passed']
    record = dict(study=885,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],reference_gap=reference_gap,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
