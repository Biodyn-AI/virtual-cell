"""Paired comparisons for genuinely withheld pairs and earlier, richer input budgets."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from scripts import growth1087 as fit
from scripts.growth1087 import base,checked,digest,lock,write
from scripts.growth1078_score import old,previous

PRIOR = base.ROOT/'analyses/2026-12-22-growth-1078'
SOURCE = '4e64629175f400b18fb7ec57da48fba6b6843fb498e4f8f68bec803c20899d1c'
HISTORY = '9404f9fa16d8936b585c9fd530e972247b833cefc85b99a9f87a18c923f67dad'
REVIEW = '0be422a5c78e373fc5f3e7001e4c7ab9924a21efa95aa659c36e71a333f48920'
SENSITIVITY = '4c814cbcc967b0d0b239206bec7bd99ce021f1ffb8a6b63d06c03eb4fa973225'
FIELDS = ['purged','six','previous_six','previous_all','previous_matched','all']
FIXED = list(range(9))+list(range(45,56))


def authenticate(root,pin):
    checked(fit.PLAN,SOURCE)
    rec = json.loads(checked(root/'issued.json',pin).read_text())
    assert rec['study']==1087 and rec['plan']==SOURCE and rec['roster']==base.ROSTER and rec['names']==fit.NAMES
    lock(root,'issue',rec['lock'])
    for name,h in rec['files'].items():
        checked(root/name,h)
    prior = json.loads(checked(PRIOR/'scores/summary.json',HISTORY).read_text())
    assert json.loads(checked(PRIOR/'verification.json',REVIEW).read_text())['scores']==HISTORY
    assert prior['outcomes']==old.SCORED
    s = json.loads(checked(PRIOR/'sensitivity/summary.json',SENSITIVITY).read_text())
    assert s['main']==HISTORY
    issued = json.loads(checked(PRIOR/'sensitivity/issued.json',s['issue']).read_text())
    return prior,issued


def bank(p,h):
    pairs = list(combinations(range(9),2))
    names = fit.NAMES[:9]+[fit.NAMES[a]+'+'+fit.NAMES[b] for a,b in pairs]
    names += ['1078_'+k+'_'+a for k in ('raw','output','input') for a in ('transfer','scratch','shuffled')]
    names += ['unexpected1078','exact_zero1078','stack']
    return names,np.column_stack([p[:,:9],*[(p[:,a]+p[:,b])/2 for a,b in pairs],h[:,2:],h[:,:2],p[:,9]])


def targets(values,past):
    local = values[:,:45].min(1)
    old_six = values[:,45:54].min(1)
    restored = np.minimum(past,values[:,[54]])
    return np.column_stack([local,np.minimum(local,old_six),old_six,restored,
                            np.minimum(values[:,:56].min(1),restored[:,0])])


def decision(panels):
    passes = []
    for field in ('purged','six','all'):
        rows = [panels[s+'_date']['groups'][field] for s in base.SIZES]
        passes.append(all(passes) and all(z['negative']==0 and z['ci']['0.975'][0]>0 for z in rows))
    return passes


def panel(folder,key,rows,y,names,p,previous_results):
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = old.omissions(rows,tag)
    nd = len(tags)
    err = abs(p-y[:,None])
    sampled = np.vstack([w@err,*(z@err for z in old.draws(rows,tag,2048))])
    del w
    path = PRIOR/'scores'/(key+'.npz')
    with np.load(checked(path,previous_results['files'][path.name])) as f:
        assert tags==f['omissions'].tolist() and f['groups'][:2].tolist()==['all','matched']
        np.testing.assert_allclose(f['sampled'][:,-1],sampled[:,54],rtol=0.,atol=2.e-10)
        old_min = f['sampled'][:,[-1]]+f['gains'][:,:2]
    selected = targets(sampled,old_min)
    delta = np.column_stack([selected,sampled[:,FIXED]])-sampled[:,[-1]]
    fixed = err[:,FIXED]-err[:,[-1]]
    long = np.vstack([z@fixed for z in old.draws(rows,tag,32768)])
    earlier = previous_results['panels'][key]['groups']
    winners = [names[sampled[0,:45].argmin()],names[sampled[0,:54].argmin()],names[45+sampled[0,45:54].argmin()]]
    winners += [earlier[k]['winner'] if old_min[0,j]<=sampled[0,54] else names[54]
                for j,k in enumerate(('all','matched'))]
    winners.append(winners[3] if selected[0,3]<=sampled[0,:56].min() else names[sampled[0,:56].argmin()])
    labels = FIELDS+[names[i] for i in FIXED]
    winners += labels[len(FIELDS):]
    report = dict(wells=len(rows),pairs=rows.pair.nunique(),omissions=nd-1,draws=len(sampled)-nd,
                  fixed_draws=len(long),mae=sampled[0,-1],groups={},screen={})
    for j,k in enumerate(labels):
        cost = sampled[0,-1]+delta[0,j]
        item = dict(winner=winners[j],mae=cost,pct=100.*delta[0,j]/cost,**previous.describe(delta[:,j],nd))
        if j>=len(FIELDS):
            item['fixed_ci'] = old.stats(long[:,j-len(FIELDS)])
        report['groups'][k] = item
    for j,k in enumerate(names[:45]):
        row = dict(mae=sampled[0,j])
        for a,b in [('previous_six',2),('previous_all',3)]:
            row[a] = previous.describe(selected[:,b]-sampled[:,j],nd)
        report['screen'][k] = row
    np.savez_compressed(folder/path.name,omissions=tags,sampled=sampled,names=names,groups=labels,
                        fixed_draws=long,gains=delta)
    print(key,report['mae'],winners[:4],delta[0,:6],flush=True)
    return report


def score(root,issued,score_lock):
    lock(root,'score',score_lock)
    prior,transfer = authenticate(root,issued)
    out = root/'scores'
    out.mkdir()
    reader = base.release('nci_unmeasured_scored',old.SCORED,manifest='release.sha256')
    panels = {}
    start = 0
    for site in base.SIZES:
        rows = base.roster(site,'held')
        name = site+'.npz'
        with np.load(root/'predictions.npz') as f, np.load(checked(PRIOR/'sensitivity'/name,transfer['files'][name])) as g:
            sl = slice(start,start+len(rows))
            np.testing.assert_array_equal(rows.center,f['ids'][sl])
            np.testing.assert_array_equal(rows.center,g['ids'])
            labels,p = bank(f['values'][sl],g['values'])
        start += len(rows)
        with np.load(reader('held/'+site+'_outcomes.npz')) as f:
            np.testing.assert_array_equal(rows.center,f['ids'])
            y = f['values']
        count = rows.groupby('pair').line.transform('nunique').to_numpy()
        for view,mask in [('date',count>0),('experiment',count>0),('single',count==1),('multiple',count>1)]:
            key = site+'_'+view
            panels[key] = panel(out,key,rows[mask],y[mask],labels,p[mask],prior)
    files = {f.name:digest(f) for f in sorted(out.glob('*.npz'))}
    strict,six,full = decision(panels)
    write(out/'summary.json',dict(study=1087,issued=issued,lock=score_lock,prior=HISTORY,sensitivity=SENSITIVITY,
                              outcomes=old.SCORED,files=files,panels=panels,passed=strict,six=six,full=full))


if __name__=='__main__':
    score(Path(sys.argv[1]),*sys.argv[2:])
