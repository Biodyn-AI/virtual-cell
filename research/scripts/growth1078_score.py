"""1078. Retain the 1071 fields, append transfer controls and reselect by paired draw."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from scripts import growth1078_issue as fit
from scripts.growth1078_issue import digest,lock,checked,write,PRIOR
from scripts import growth1057_score as previous
from scripts.growth1057_score import base,old

ISSUED = '58e09a1992d539b0572be3c5eb2f3968a4058ff24d6e804047f90a92a7e886ba'
PAST = '06731c7680dbdc5cca40ca525b5154e0e4f1e9e6d79c6ef34a71a6fdc76c1d97'
REVIEW = '281622daff97a2b777e4542a727b73f2102496966917ca1568d8b0709b3b8e2a'
FIXED = fit.NAMES[:-1]+fit.HISTORY
EXTRA = ['aligned_transfer','blend_transfer']


def authenticate(root,pin):
    checked(Path('results/growth1078_issued.json'),ISSUED)
    issue = json.loads(checked(root/'issued.json',ISSUED).read_text())
    assert issue['names']==fit.NAMES and issue['history']==fit.HISTORY and issue['training']==fit.TRAIN
    assert issue['study']==1078 and issue['parent']==fit.PARENT and issue['plan']==fit.train.PLAN
    lock(root,'issue',issue['lock'])
    lock(root,'score',pin)
    for name,h in issue['files'].items():
        checked(root/name,h)
    review = json.loads(checked(Path('results/growth1071_verification.json'),REVIEW).read_text())
    assert review['scores']==PAST and review['issued']==fit.PARENT
    checked(Path('results/growth1071_scores.json'),PAST)
    history = json.loads(checked(PRIOR/'scores/summary.json',PAST).read_text())
    assert history['issued']==fit.PARENT and history['outcomes']==old.SCORED
    return history


def candidates(p,h):
    pairs = list(combinations(range(13),2))
    names = fit.NAMES[:-1]+[fit.NAMES[i]+'+'+fit.NAMES[j] for i,j in pairs]
    return names,np.column_stack([p[:,:13],*[.5*(p[:,i]+p[:,j]) for i,j in pairs],h,p[:,-1]])


def select(values,earlier):
    prior = np.minimum(earlier,values[:,[91]])
    controls = values[:,:91].min(1,keepdims=True)
    return np.column_stack([np.minimum(prior,controls),prior,controls])


def fixed(errors):
    main = errors[:,np.r_[0:13,91:96]]-errors[:,[-1]]
    return np.column_stack([main,errors[:,9]-errors[:,8],errors[:,11]-errors[:,10]])


def passed(panels):
    both = [panels[s+'_date']['groups'] for s in ('FF','FG')]
    ok = all(g[k]['negative']==0 and g[k]['ci']['0.975'][0]>0 for g in both for k in ('all','matched'))
    return ok,ok and all(g[k]['negative']==0 and g[k]['fixed_ci']['0.975'][0]>0 for g in both for k in FIXED[:3])


def panel(folder,key,r,y,names,p,history):
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = old.omissions(r,third)
    nd = len(tags)
    errors = abs(p-y[:,None])
    sampled = np.vstack([w@errors,*(block@errors for block in old.draws(r,third,2048))])
    del w
    path = PRIOR/'scores'/(key+'.npz')
    with np.load(checked(path,history['files'][path.name])) as f:
        assert tags==f['omissions'].tolist() and f['groups'][:2].tolist()==previous.FIELDS[:2]
        np.testing.assert_allclose(sampled[:,91],f['sampled'][:,-1],atol=2.e-10,rtol=0.)
        archived = f['sampled'][:,[-1]]+f['gains'][:,:2]
    targets = select(sampled,archived)
    short = np.column_stack([targets-sampled[:,[-1]],fixed(sampled)])
    error_delta = fixed(errors)
    long = np.vstack([block@error_delta for block in old.draws(r,third,32768)])
    # Keep the original label on ties and include 1071 itself in each prior field.
    prior = [history['panels'][key]['groups'][k]['winner'] if a<=sampled[0,91] else fit.HISTORY[0]
             for k,a in zip(previous.FIELDS[:2],archived[0],strict=True)]
    best = names[sampled[0,:91].argmin()]
    winners = [prior[j] if targets[0,j+2]<=targets[0,4] else best for j in (0,1)]
    winners += prior+[best]+FIXED+[fit.NAMES[9],fit.NAMES[11]]
    report = dict(wells=len(r),pairs=int(r.pair.nunique()),omissions=nd-1,draws=len(sampled)-nd,
                  fixed_draws=len(long),mae=sampled[0,-1],groups={},screen={})
    keys = previous.FIELDS+FIXED+EXTRA
    for j,(label,winner) in enumerate(zip(keys,winners,strict=True)):
        cost = sampled[0,8 if j==23 else 10 if j==24 else -1]
        mae = cost+short[0,j]
        row = dict(winner=winner,candidate=cost,mae=mae,pct=100.*short[0,j]/mae,**previous.describe(short[:,j],nd))
        if j>=5:
            row['fixed_ci'] = old.stats(long[:,j-5])
        report['groups'][label] = row
    for j,name in enumerate(names):
        report['screen'][name] = dict(mae=sampled[0,j],prior=previous.describe(targets[:,2]-sampled[:,j],nd),
                                     prior_matched=previous.describe(targets[:,3]-sampled[:,j],nd))
    np.savez_compressed(folder/path.name,groups=keys,omissions=tags,gains=short,names=names,
                        fixed_draws=long,sampled=sampled)
    print(key,report['mae'],winners[:2],short[0,[0,1,5,6,7]],flush=True)
    return report


def score(root,pin):
    history = authenticate(root,pin)
    folder = root/'scores'
    folder.mkdir()
    reader = base.release('nci_unmeasured_scored',old.SCORED,manifest='release.sha256')
    panels = {}
    for site in ('FF','FG'):
        rows = base.roster(site,'held')
        with np.load(root/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            assert z['names'].tolist()==fit.NAMES
            names,p = candidates(z['values'],z['history'])
            assert p.shape==(len(rows),97) and np.isfinite(p).all()
        with np.load(reader('held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        count = rows.groupby('pair').line.transform('nunique').to_numpy()
        for view,mask in [('date',count>0),('experiment',count>0),('single',count==1),('multiple',count>1)]:
            k = site+'_'+view
            panels[k] = panel(folder,k,rows[mask],y[mask],names,p[mask],history)
    ok,reason = passed(panels)
    files = {f.name:digest(f) for f in sorted(folder.glob('*.npz'))}
    write(folder/'summary.json',dict(study=1078,issued=ISSUED,lock=pin,prior=PAST,outcomes=old.SCORED,
                                     files=files,panels=panels,passed=ok,attribution=reason))


if __name__=='__main__':
    score(Path(sys.argv[1]),sys.argv[2])
