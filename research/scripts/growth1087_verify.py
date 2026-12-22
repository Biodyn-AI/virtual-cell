"""Independently replay the purged assessment, then score the additional learner."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scripts import growth1087_replay as forecast
from scripts import growth1087_score as score
from scripts.growth1087_replay import g,fit,v

SCORES = '41c559ef78b1e823ee911c13da62cb35e50747c821570e85835dce00eb66dc8d'
NEW = ['prior_purged','prior_six','prior_all','purged','six','all','stack','gate','correction','half']


def reselect(x,old):
    local = x[:,:45].min(1)
    earlier = x[:,45:54].min(1)
    six = np.minimum(local,earlier)
    broad = np.minimum(old[:,0],x[:,54])
    all_values = np.minimum.reduce([six,broad,x[:,55]])
    fields = np.column_stack([local,six,earlier,broad,np.minimum(old[:,1],x[:,54]),all_values])
    prior = np.minimum(fields[:,[0,1,5]],x[:,[56]])
    return fields,np.column_stack([prior,np.minimum(prior,x[:,57:60].min(1,keepdims=True))])


def check(row,delta,n):
    v.near([row['gain'],row['worst_deletion']],[delta[0],delta[1:n].min()])
    assert row['negative']==int((delta[1:n]<=0).sum())
    v.limits(row['ci'],delta[n:])


def replay(root,key,rows,labels,p,y,previous,summary):
    report = summary['panels'][key]
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = v.deletions(rows,tag)
    nd = len(tags)
    loss = np.abs(y[:,None]-p)
    values = np.vstack([w@loss,*(z@loss for z in v.sampling(rows,tag,2048))])
    del w
    v.near(v.pair_average(loss,rows.pair),values[0])
    fixed = np.r_[0:9,45:56]
    base = loss[:,fixed]-loss[:,[56]]
    additional = loss[:,56:60]-loss[:,[60]]
    fixed_errors = np.column_stack([base,additional])
    long = np.vstack([z@fixed_errors for z in v.sampling(rows,tag,32768)])
    name = key+'.npz'
    with np.load(v.checked(score.PRIOR/'scores'/name,previous['files'][name])) as f:
        np.testing.assert_array_equal(f['omissions'],tags)
        v.near(f['sampled'][:,-1],values[:,54])
        old = f['sampled'][:,[-1]]+f['gains'][:,:2]
    fields,extra = reselect(values,old)
    contrasts = np.column_stack([fields,values[:,fixed]])-values[:,[56]]
    names = score.FIELDS+[labels[j] for j in fixed]
    with np.load(v.checked(root/'scores'/name,summary['files'][name])) as f:
        np.testing.assert_array_equal(f['omissions'],tags)
        np.testing.assert_array_equal(f['names'],labels[:57])
        np.testing.assert_array_equal(f['groups'],names)
        gap = max(v.near(f['sampled'],values[:,:57]),v.near(f['fixed_draws'],long[:,:20]),
                  v.near(f['gains'],contrasts))
    assert report['omissions']==nd-1 and report['draws']==len(values)-nd and report['fixed_draws']==len(long)
    assert report['wells']==len(rows) and report['pairs']==rows.pair.nunique()
    v.near(report['mae'],values[0,56])
    def winner(a,b):
        return labels[a+values[0,a:b].argmin()]
    earlier = previous['panels'][key]['groups']
    winners = [winner(0,45),winner(0,54),winner(45,54)]
    winners += [earlier[k]['winner'] if old[0,j]<=values[0,54] else labels[54]
                for j,k in enumerate(('all','matched'))]
    winners.append(winners[3] if fields[0,3]<=values[0,:56].min() else winner(0,56))
    winners += names[6:]
    for j,k in enumerate(names):
        r = report['groups'][k]
        assert r['winner']==winners[j]
        actual = contrasts[0,j]+values[0,56]
        v.near([r['mae'],r['pct']],[actual,100*(1-values[0,56]/actual)])
        check(r,contrasts[:,j],nd)
        if j>=6:
            v.limits(r['fixed_ci'],long[:,j-6])
    for j,k in enumerate(labels[:45]):
        r = report['screen'][k]
        v.near(r['mae'],values[0,j])
        for a,b in [('previous_six',2),('previous_all',3)]:
            check(r[a],fields[:,b]-values[:,j],nd)
    # Extra controls compete on exactly the same weights, restoring the original nominee.
    new_delta = np.column_stack([extra,values[:,56:60]])-values[:,[60]]
    cost = values[0,60]
    chosen = [winners[i] if fields[0,i]<=values[0,56] else 'stack' for i in [0,1,5]]
    chosen += [chosen[j] if extra[0,j]<=values[0,57:60].min() else winner(57,60) for j in range(3)]
    chosen += labels[56:60]
    out = dict(mae=cost,groups={},screen={},main_gap=gap,draws=len(values)-nd,
               fixed_draws=len(long),omissions=nd-1)
    for j,name_j in enumerate(NEW):
        r = dict(mae=cost+new_delta[0,j],winner=chosen[j],**score.previous.describe(new_delta[:,j],nd))
        if j>=6:
            r['fixed_ci'] = score.old.stats(long[:,20+j-6])
            v.limits(r['fixed_ci'],long[:,20+j-6])
        check(r,new_delta[:,j],nd)
        out['groups'][name_j] = r
    for j in range(57,61):
        out['screen'][labels[j]] = dict(mae=values[0,j],
            **{name_j:score.previous.describe(extra[:,k]-values[:,j],nd) for k,name_j in enumerate(NEW[:3])})
    np.savez_compressed(root/'conditional'/name,omissions=tags,groups=NEW,names=labels[56:],
                        gains=new_delta,fixed_draws=long[:,20:],sampled=values[:,56:])
    print(key,gap,cost,new_delta[0,:6],flush=True)
    return out


def verify(root,pin):
    fit.lock(root,'verify',pin)
    prior,sensitivity = score.authenticate(root,g.PIN)
    summary = json.loads(v.checked(root/'scores/summary.json',SCORES).read_text())
    assert summary['issued']==g.PIN and summary['prior']==score.HISTORY and summary['outcomes']==score.old.SCORED
    fit.lock(root,'score',summary['lock'])
    folder = root/'conditional'
    extra = json.loads(v.checked(folder/'issued.json',forecast.PIN).read_text())
    assert extra['parent']==g.PIN and extra['names']==g.ARMS
    fit.lock(root,'conditional',extra['lock'])
    a,b = np.triu_indices(9,1)
    main = fit.NAMES
    names = main[:9]+[main[i]+'+'+main[j] for i,j in zip(a,b,strict=True)]
    names += ['1078_'+k for k in sensitivity['names'][2:]]+['unexpected1078','exact_zero1078','stack']+g.ARMS
    start,panels = 0,{}
    for site in ('FF','FG'):
        rows = pd.read_csv(v.original('nci_unmeasured_issued',f'held/{site}_roster.csv.gz'))
        end = start+len(rows)
        with np.load(root/'predictions.npz') as f, np.load(v.checked(folder/'predictions.npz',extra['files']['predictions.npz'])) as z:
            for file in (f,z):
                np.testing.assert_array_equal(file['ids'][start:end],rows.center)
            x,additional = f['values'][start:end],z['values'][start:end]
        with np.load(v.checked(score.PRIOR/'sensitivity'/(site+'.npz'),sensitivity['files'][site+'.npz'])) as old:
            np.testing.assert_array_equal(old['ids'],rows.center)
            r = old['values']
        p = np.column_stack([x[:,:9],.5*(x[:,a]+x[:,b]),np.roll(r,-2,axis=1),x[:,9],additional])
        with np.load(v.original('nci_unmeasured_scored',f'held/{site}_outcomes.npz')) as f:
            np.testing.assert_array_equal(f['ids'],rows.center)
            y = f['values']
        start = end
        count = rows.pair.map(rows.groupby('pair').line.nunique()).to_numpy()
        for view,mask in [('date',count>0),('experiment',count>0),('single',count==1),('multiple',count>1)]:
            key = site+'_'+view
            panels[key] = replay(root,key,rows[mask],names,p[mask],y[mask],prior,summary)
    def passed(record,keys):
        return all(g['worst_deletion']>0 and g['ci']['0.975'][0]>0
                   for k in keys for s in ('FF_date','FG_date') for g in [record[s]['groups'][k]])
    decisions = {}
    for i,k in enumerate(('passed','six','full')):
        groups = ['purged','six','all'][:i+1]
        assert summary[k]==passed(summary['panels'],groups)
        decisions[k] = passed(panels,groups)
    files = {f.name:fit.digest(f) for f in sorted(folder.glob('F*.npz'))}
    fit.write(root/'verification.json',dict(study=1087,scores=SCORES,conditional=forecast.PIN,lock=pin,
             main_verified=True,additional_decisions=decisions,panels=panels,files=files))


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
