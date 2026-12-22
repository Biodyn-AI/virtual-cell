"""999 retrospective audit. Paired comparisons and omission of one scored target."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_kriging_score as score
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

DOC = 'docs/systems_citrate_kriging_audit_plan.md'
PLAN = '33186c87e5f1bf4a045a8c943955fc90930ef302ea4d6bab32c65734c32843e2'
CODE = ('scripts/systems_citrate_kriging_audit.py','tests/test_systems_citrate_kriging_audit.py')


def people(d,loss,mask,omit):
    selected = mask.copy()
    if omit is not None:
        selected[:,omit] = False
    count = selected.sum(1)
    require(count.min()>0,'Empty target set')
    by_tumor = np.where(selected[:,:,None],loss,0.).sum(1)/count[:,None]
    return score.old.average(d,by_tumor)


def contributions(d,loss,mask,winner):
    terms = (loss[:,:,winner]-loss[:,:,-1])*mask/mask.sum(1,keepdims=True)
    return score.old.average(d,terms).mean(0)


def compare(site,vals,labels,who,available,n,freq):
    require(who not in available and len(set(available))==len(available),'Invalid field')
    winner = labels[available[np.argmin(vals[0,available])]]
    rival = vals[:,available].min(1)
    checks,omissions = score.old.contrast(site,'aux','field',vals[:,who],rival,n,freq,winner,len(available))
    return dict(model=labels[who],intervals=checks,omissions=omissions)


def panel(root,site,latest,prior,registered):
    d,_,rows,_ = score.model.sets.aligned(root,site,prior)
    with np.load(score.checked(root/(site+'_pred.npz'),latest['file'])) as f:
        np.testing.assert_equal(rows,f['rows'])
        mask = f['valid']
        names = f['compounds'].tolist()
        loss = np.concatenate([score.old_aux(root,site,f),f['aux']],axis=2)
    n = len(np.unique(d))
    W,freq = score.old.sampling.schedule(n)
    labels = score.AUX_RIVALS+['full']
    require(loss.shape[2]==len(labels)==46,'Wrong number of methods')
    old = list(range(38))
    values = W@people(d,loss,mask,None)
    earlier,field = {},{}
    for k in range(38,46):
        others = [j for j in range(46) if j!=k]
        earlier[labels[k]] = compare(site,values,labels,k,old,n,freq)
        field[labels[k]] = compare(site,values,labels,k,others,n,freq)
    # The original comparison with the earlier group used only the two sampled schedules.
    for key,table in [('previous',earlier),('field',field)]:
        for group in ('intervals','omissions'):
            current = table['full'][group]
            if key=='previous' and group=='intervals':
                current = [v for v in current if v['method']=='sample']
            signed = [v for v in registered[group] if v['comparison']==key]
            for a,b in zip(current,signed,strict=True):
                for name,val in a.items():
                    if name=='comparison':
                        continue
                    if isinstance(val,str):
                        require(val==b[name],'Different rival')
                    else:
                        np.testing.assert_allclose(val,b[name],atol=1.e-10,rtol=0.)
    winner = values[0,:38].argmin()
    parts = contributions(d,loss,mask,winner)
    np.testing.assert_allclose(parts.sum(),values[0,winner]-values[0,-1],atol=1.e-12,rtol=0.)
    leave_out = {}
    for j,key in enumerate(names):
        trials = W@people(d,loss,mask,j)
        leave_out[key] = compare(site,trials,labels,45,old,n,freq)
    return dict(earlier=earlier,field=field,omitting_target=leave_out,
                point_reference=labels[winner],contributions=dict(zip(names,parts.tolist())))


def run(root,review_pin):
    lock = {line[66:]:line[:64] for line in (root/'audit.sha256').read_text().splitlines()}
    require(__debug__ and lock=={**{k:digest(REPO/k) for k in CODE},DOC:PLAN} and
            digest(REPO/DOC)==PLAN,'Supplement changed')
    review = score.record(root/'review.json',review_pin)
    issue = score.record(root/'issued.json',review['issue'])
    folder = root/'scores'
    ledger = score.record(folder/'assessment.json',review['assessment'])
    require(ledger['predictions']==review['issue'] and ledger['study']==999 and
            ledger['code']=={k:digest(REPO/k) for k in score.model.CODE},'Wrong comparison')
    masked = score.record(folder/'auxiliary.json',ledger['auxiliary_sha256'])
    sets = score.model.sets
    inputs = score.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)['sites']
    sites = {s:panel(root,s,issue['sites'][s],inputs[s],masked['sites'][s]) for s in SITES}
    path = root/'audit.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,review=review_pin,study=999,sites=sites),out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
