"""Paired lead against the complete previous fields and all 45 new alternatives."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import growth1063_issue as fit
from scripts import growth1057_score as previous
from scripts.growth1057_score import base,old

LOCK = '480582537dd646641d1d75a5df9a5df6b65baf4732acf2eef09f4bb2d5afcf82'
SCORES = '73f662021fdc9079a54b253172811f15d5509d56ac6edfad16bbc000819be98e'
CHECK = '61c4aa1907b6cc6bc712e9a39f14eb775d40189caa0b1f2e523e04e620be457c'
FIXED = fit.NAMES[:-1]+fit.HISTORY


def authenticate(root,pin,lock):
    fit.lock(root,'issue',LOCK)
    fit.lock(root,'score',lock)
    assert fit.digest(root/'issued.json')==pin==fit.digest(Path('results/growth1063_issued.json'))
    proof = json.loads((root/'issued.json').read_text())
    assert proof['plan']==fit.PLAN and proof['parent']==fit.PARENT and proof['lock']==LOCK
    assert proof['names']==fit.NAMES and proof['history']==fit.HISTORY
    for name,h in proof['files'].items():
        assert fit.digest(root/name)==h
    assert fit.digest(Path('results/growth1057_verification.json'))==CHECK
    source = previous.OUT/'summary.json'
    assert fit.digest(source)==SCORES==fit.digest(Path('results/growth1057_scores.json'))
    history = json.loads(source.read_text())
    assert history['issued']==fit.PARENT and history['outcomes']==old.SCORED
    return history


def prepare(x):
    a,b = previous.previous.control_pairs(10).T
    names = [fit.NAMES[i] if i==j else fit.NAMES[i]+'+'+fit.NAMES[j] for i,j in zip(a,b,strict=True)]
    return names,np.column_stack([.5*(x[:,a]+x[:,b]),x[:,10:],x[:,9]])


def reselect(earlier,ref,controls):
    """Negative IDs refer to the earlier winner (-1) and the earlier nominee (-2)."""
    rivals = np.minimum(earlier,0.)+ref[:,None]
    which = np.where(earlier<=0.,-1,-2)
    best = controls.min(1,keepdims=True)
    ids = controls.argmin(1)[:,None]
    return (np.column_stack([np.minimum(rivals,best),rivals,best]),
            np.column_stack([np.where(rivals<=best,which,ids),which,ids]))


def passed(panels):
    both = [panels[s+'_date']['groups'] for s in ('FF','FG')]
    ok = all(g[k]['negative']==0 and g[k]['ci']['0.975'][0]>0 for g in both for k in ('all','matched'))
    return ok,ok and all(g[k]['fixed_ci']['0.975'][0]>0 for g in both
                         for k in ('unshrunk1052','uniform1063','nonlinear1063'))


def evaluate(folder,key,r,y,p,history):
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = old.omissions(r,third)
    nd = len(tags)
    names,matrix = prepare(p)
    losses = abs(matrix-y[:,None])
    sampled = np.vstack([w@losses,*(block@losses for block in old.draws(r,third,2048))])
    path = previous.OUT/(key+'.npz')
    assert fit.digest(path)==history['files'][path.name]
    with np.load(path) as a:
        assert tags==a['omissions'].tolist() and a['groups'][:2].tolist()==['all','matched']
        np.testing.assert_allclose(sampled[:,45],a['sampled'][:,-1],atol=2.e-10,rtol=0.)
        best,ids = reselect(a['gains'][:,:2],sampled[:,45],sampled[:,:45])
    short = np.column_stack([best,sampled[:,:9],sampled[:,45:-1]])-sampled[:,[-1]]
    delta = np.column_stack([losses[:,:9],losses[:,45:-1]])-losses[:,[-1]]
    long = np.vstack([block@delta for block in old.draws(r,third,32768)])
    top = []
    for j,i in enumerate(ids[0]):
        if i==-1:
            top.append(history['panels'][key]['groups'][previous.FIELDS[j%2]]['winner'])
        else:
            top.append(names[i] if i>=0 else 'uniform1057')
    report = dict(wells=len(r),pairs=int(r.pair.nunique()),omissions=nd-1,draws=len(sampled)-nd,
                  fixed_draws=len(long),mae=sampled[0,-1],first=bool(short[0,0]>0.),groups={},screen={})
    keys = previous.FIELDS+FIXED
    for j,(label,winner) in enumerate(zip(keys,top+FIXED,strict=True)):
        gain = short[:,j]
        mae = sampled[0,-1]+gain[0]
        row = dict(winner=winner,mae=mae,pct=100.*gain[0]/mae,**previous.describe(gain,nd))
        if label in FIXED:
            row['fixed_ci'] = old.stats(long[:,j-5])
        report['groups'][label] = row
    for j,name in enumerate(names):
        report['screen'][name] = dict(mae=sampled[0,j],prior=previous.describe(best[:,2]-sampled[:,j],nd),
                                     prior_matched=previous.describe(best[:,3]-sampled[:,j],nd))
    np.savez_compressed(folder/path.name,groups=keys,omissions=tags,gains=short,winners=ids,
                        names=names,fixed_draws=long,sampled=sampled)
    print(key,report['mae'],report['groups']['all']['winner'],report['groups']['all']['pct'],flush=True)
    return report


def score(root,pin,lock):
    history = authenticate(root,pin,lock)
    folder = root/'scores'
    folder.mkdir()
    reader = base.release('nci_unmeasured_scored',old.SCORED,manifest='release.sha256')
    panels = {}
    for site in ('FF','FG'):
        r = base.roster(site,'held')
        with np.load(root/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            assert z['names'].tolist()==fit.NAMES
            p = np.column_stack([z['values'],z['history']])
        with np.load(reader('held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        assert np.isfinite(y).all() and y.shape==(len(r),)
        count = r.groupby('pair').line.transform('nunique').to_numpy()
        for view,mask in [('date',count>0),('experiment',count>0),('single',count==1),('multiple',count>1)]:
            k = site+'_'+view
            panels[k] = evaluate(folder,k,r[mask],y[mask],p[mask],history)
    ok,reason = passed(panels)
    files = {f.name:fit.digest(f) for f in sorted(folder.glob('*.npz'))}
    fit.write(folder/'summary.json',dict(study=1063,issued=pin,lock=lock,prior=SCORES,outcomes=old.SCORED,
                                        files=files,panels=panels,passed=ok,attribution=reason))


if __name__=='__main__':
    score(Path(sys.argv[1]),*sys.argv[2:])
