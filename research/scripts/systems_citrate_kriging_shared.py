"""999 post hoc comparison with an identical six-compound target roster."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_kriging_audit as audit
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

PLAN = '45a448c893f3570ec0767c88c406ae0870c2cbcb25ed30e35024ffa97f3c967d'
DOC = 'docs/systems_citrate_kriging_shared_plan.md'
CODE = ('scripts/systems_citrate_kriging_shared.py','tests/test_systems_citrate_kriging_shared.py')
TARGETS = ('lactate','malate','glutamate','pyruvate','aspartate','glutamine')


def select(names, valid, totals):
    require(len(names)==len(set(names)) and set(TARGETS)<=set(names),'Missing or duplicate targets')
    eligible = valid & np.isin(names,TARGETS)
    require(eligible.any(1).all() and [eligible[:,names.index(k)].sum() for k in TARGETS]==totals,
            'Invalid coverage')
    return eligible


def panel(root,site,latest,prior,registered):
    score = audit.score
    d,_,rows,_ = score.model.sets.aligned(root,site,prior)
    totals = [registered['compounds'][key]['count'] for key in TARGETS]
    with np.load(score.checked(root/(site+'_pred.npz'),latest['file'])) as f:
        np.testing.assert_equal(rows,f['rows'])
        mask = select(f['compounds'].tolist(),f['valid'],totals)
        loss = np.concatenate([score.old_aux(root,site,f),f['aux']],axis=2)
    n = len(np.unique(d))
    W,freq = score.old.sampling.schedule(n)
    labels = score.AUX_RIVALS+['full']
    require(loss.shape[2]==len(labels)==46,'Wrong number of methods')
    values = W@audit.people(d,loss,mask,None)
    earlier,field = {},{}
    for k in range(38,46):
        others = [j for j in range(46) if j!=k]
        earlier[labels[k]] = audit.compare(site,values,labels,k,list(range(38)),n,freq)
        field[labels[k]] = audit.compare(site,values,labels,k,others,n,freq)
    return dict(earlier=earlier,field=field,eligible=totals,minimum=int(mask.sum(1).min()))


def run(root,review_pin):
    score = audit.score
    for name,code,doc,plan in [('audit',audit.CODE,audit.DOC,audit.PLAN),('shared',CODE,DOC,PLAN)]:
        lock = {line[66:]:line[:64] for line in (root/(name+'.sha256')).read_text().splitlines()}
        require(__debug__ and lock=={**{k:digest(REPO/k) for k in code},doc:plan} and
                digest(REPO/doc)==plan,'Changed code or plan')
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
    path = root/'shared.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,review=review_pin,study=999,targets=TARGETS,sites=sites),out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
