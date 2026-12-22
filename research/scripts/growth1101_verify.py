"""Recompute costs, all scheduled omissions and limits, including every 1087 method."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts import growth1101_score as score
from scripts.growth1101_replay import ISSUED,fit
from scripts.growth1087_verify import check,v

SCORED = '7d77d252237f7d7defdf51863d6a48375801461f808afc2fdf51142f22fd8241'
REPLAY = 'afe270baa53ca9cbcedc6c7df4a9e365d820a308f83dc873302a30bb4fcd4e1f'


def recompute(original,extra,full,current):
    strict = np.column_stack([original[:,:45],extra])
    assert strict.shape[1]==50
    six = np.column_stack([strict,original[:,45:54]])
    new = current[:,:15]
    fields = [strict,six,np.column_stack([strict,new]),np.column_stack([six,new]),
              np.column_stack([full,extra[:,4],new]),new]
    return np.column_stack([x.min(1) for x in fields])


def common(groups):
    def passes(k,a,b):
        return all(item['gain']>2.e-9 and (not a or item['negative']==0)
                   and (not b or item['ci']['0.975'][0]>0) for item in (g[k] for g in groups))
    return {key:[k for k in groups[0] if passes(k,u,j)]
            for key,u,j in [('point',0,0),('omissions',1,0),('limits',0,1),('both',1,1)]}


def inspect(root,key,rows,y,values,names,main,review,scores):
    r = scores['panels'][key]
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = v.deletions(rows,tag)
    nd = len(tags)
    loss = abs(values-y[:,None])
    costs = np.vstack([w@loss,*(block@loss for block in v.sampling(rows,tag,2048))])
    del w
    v.near(v.pair_average(loss,rows.pair),costs[0])
    fixed = np.r_[0:5,15:19]
    delta = loss[:,fixed]-loss[:,[-1]]
    long = np.vstack([block@delta for block in v.sampling(rows,tag,32768)])
    file = key+'.npz'
    paths = [(score.ROOT/'scores',main),(score.ROOT/'conditional',review),(root/'scores',scores)]
    a,b,c = [v.checked(folder/file,entry['files'][file]) for folder,entry in paths]
    with np.load(a) as first,np.load(b) as second,np.load(c) as new:
        for f in (first,second,new):
            np.testing.assert_array_equal(f['omissions'],tags)
        np.testing.assert_array_equal(new['names'],names)
        np.testing.assert_array_equal(new['groups'],list(r['groups']))
        prev,adaptive = first['sampled'],second['sampled']
        v.near(costs[:,15:19],np.column_stack([prev[:,1],prev[:,56],adaptive[:,4],adaptive[:,1]]))
        direct = first['sampled'][:,-1]+first['gains'][:,5]
        prior_all = np.column_stack([direct,adaptive[:,:4]]).min(1)
        v.near(prior_all,adaptive[:,4]+second['gains'][:,5])
        reference = recompute(prev,adaptive,prior_all,costs)
        margins = np.column_stack([reference,costs[:,fixed]])-costs[:,[-1]]
        gap = max(v.near(costs,new['sampled']),v.near(long,new['fixed_draws']),v.near(margins,new['gains']))
        old_names = first['names'].tolist()[:45]+second['names'].tolist()+first['names'].tolist()[45:54]
        earlier = np.r_[prev[0,:45],adaptive[0],prev[0,45:54]]
    winners = [old_names[earlier[:i].argmin()] for i in [50,59]]
    local = names[costs[0,:15].argmin()]
    winners += [winners[i] if reference[0,i]<=reference[0,5] else local for i in (0,1)]
    history = review['panels'][key]['groups']['all']['winner'] if prior_all[0]<adaptive[0,4] else 'conditional'
    winners += [history if min(prior_all[0],adaptive[0,4])<=reference[0,5] else local,local]
    winners += [names[j] for j in fixed]
    assert r['draws']==len(costs)-nd and r['fixed_draws']==len(long) and r['omissions']==nd-1
    assert r['wells']==len(rows) and r['pairs']==rows.pair.nunique()
    v.near(r['mae'],costs[0,-1])
    for j,k in enumerate(score.KEYS+[names[t] for t in fixed]):
        item = r['groups'][k]
        assert item['winner']==winners[j]
        actual = costs[0,-1]+margins[0,j]
        v.near([item['mae'],item['pct']],[actual,100*(1.-r['mae']/actual)])
        check(item,margins[:,j],nd)
        if j>=6:
            v.limits(item['fixed_ci'],long[:,j-6])
    for j,k in enumerate(names[:15]):
        item = r['screen'][k]
        v.near(item['mae'],costs[0,j])
        for i,group in enumerate(('previous_purged','previous_six')):
            check(item[group],reference[:,i]-costs[:,j],nd)
    print(key,gap,flush=True)
    return gap


def run(root,pin):
    fit.lock(root,'verify',pin)
    main,review = score.authenticate(root,ISSUED)
    assert json.loads(v.checked(root/'replay.json',REPLAY).read_text())['issued']==ISSUED
    scores = json.loads(v.checked(root/'scores/summary.json',SCORED).read_text())
    assert scores['issued']==ISSUED and scores['prior']==score.VERIFIED and scores['outcomes']==score.old.SCORED
    fit.lock(root,'score',scores['lock'])
    a,b = np.triu_indices(5,k=1)
    names = fit.NAMES[:5]+[fit.NAMES[i]+'+'+fit.NAMES[j] for i,j in zip(a,b,strict=True)]
    names += ['direct','stack','conditional','gate','balanced']
    with np.load(root/'predictions.npz') as f:
        ids = f['ids']
        p = f['values']
    earlier = []
    for folder,h,ix in [(score.ROOT,fit.PARENT,[1,9]),(score.ROOT/'conditional',review['conditional'],[3,0])]:
        rec = json.loads(v.checked(folder/'issued.json',h).read_text())
        with np.load(v.checked(folder/'predictions.npz',rec['files']['predictions.npz'])) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            earlier.append(f['values'][:,ix])
    packet = np.column_stack([p[:,:5],.5*(p[:,a]+p[:,b]),*earlier,p[:,-1]])
    panels,start = {},0
    for site in ('FF','FG'):
        rows = pd.read_csv(v.original('nci_unmeasured_issued',f'held/{site}_roster.csv.gz'))
        end = start+len(rows)
        np.testing.assert_array_equal(rows.center,ids[start:end])
        with np.load(v.original('nci_unmeasured_scored',f'held/{site}_outcomes.npz')) as f:
            np.testing.assert_array_equal(rows.center,f['ids'])
            y = f['values']
        line = rows.pair.map(rows.groupby('pair').line.nunique()).to_numpy()
        for view,j in [('date',line>0),('experiment',line>0),('single',line==1),('multiple',line>1)]:
            k = site+'_'+view
            panels[k] = inspect(root,k,rows[j],y[j],packet[start:end][j],names,main,review,scores)
        start = end
    primary = [scores['panels'][s+'_date'] for s in ('FF','FG')]
    joint = {}
    for key in ('previous_purged','previous_six'):
        joint[key] = common([{'balanced':r['groups'][key],**{k:v[key] for k,v in r['screen'].items()}} for r in primary])
    for goal,keys,limit in [('passed',['purged','six'],'ci'),('matched',['direct','sham'],'fixed_ci')]:
        assert scores[goal]==all(r['groups'][k]['worst_deletion']>0 and r['groups'][k][limit]['0.975'][0]>0
                                for r in primary for k in keys)
    fit.write(root/'verification.json',dict(study=1101,issued=ISSUED,scores=SCORED,replay=REPLAY,lock=pin,
                                   panels=panels,joint=joint,passed=scores['passed'],matched=scores['matched']))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
