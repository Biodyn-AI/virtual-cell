"""999 supplementary diagnostic. Best possible choices after seeing each answer."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_citrate_kriging_score as score
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

DOC = 'docs/systems_citrate_kriging_choice_plan.md'
PLAN = '83d9102ff6bb61094d736e7e6cf667fad50ff89e7c119839707bccaf989f8cee'
CODE = ('scripts/systems_citrate_kriging_choice.py','tests/test_systems_citrate_kriging_choice.py')


def select(d,loss,valid):
    """Minimize at each level, keeping compound and tumor denominators fixed."""
    require(loss.shape[:2]==valid.shape and valid.any(1).all() and np.isfinite(loss).all(),
            'Missing valid target')
    n = loss.shape[2]
    average = score.old.average
    sites = np.where(valid[:,:,None],loss,0.).sum(1)/valid.sum(1,keepdims=True)
    people = average(d,sites)
    limits = dict(person=people.min(1),tumor=average(d,sites.min(1)))
    def counts(values):
        return np.bincount(values.argmin(1),minlength=n).tolist()
    choices = dict(person=counts(people),tumor=counts(sites))
    if valid.shape[1]>1:
        by_target = np.where(valid,loss.min(2),0.).sum(1)/valid.sum(1)
        limits['compound'] = average(d,by_target)
        choices['compound'] = counts(loss[valid])
    # Explicit enumeration keeps each person's indices together, even if unsorted.
    for i,person in enumerate(np.unique(d)):
        rows = [loss[j,valid[j]] for j in np.flatnonzero(d==person)]
        per_tumor = [[np.mean(row[:,k]) for k in range(n)] for row in rows]
        expected = [min(np.mean(col) for col in zip(*per_tumor)),np.mean(list(map(min,per_tumor))),
                    np.mean([np.mean([min(z) for z in row]) for row in rows])]
        values = [a[i] for a in limits.values()]
        np.testing.assert_allclose(values,expected[:len(values)],atol=1.e-13,rtol=0.)
        require(np.max(np.diff([people[i,-1],*values]))<1.e-13,'Invalid selection limit')
    return limits,choices


def compare(site,d,losses,valid,rival,records,drops,endpoint):
    n = len(np.unique(d))
    W,freq = score.old.sampling.schedule(n)
    per_tumor = losses.sum(1)/valid.sum(1,keepdims=True)
    fixed = W@score.old.average(d,per_tumor[:,-1])
    record = next(row for row in records if row['site']==site and row['comparison']=='field')
    winner,count = record['winner'],int(record['competitors'])
    def trial(values):
        return score.old.contrast(site,endpoint,'field',values,rival,n,freq,winner,count)
    registered,omissions = trial(fixed)
    def verify(expected,saved,names):
        rows = [row for row in saved if row['site']==site and row['comparison']=='field']
        for left,right in zip(expected,rows,strict=True):
            np.testing.assert_allclose([float(left[k]) for k in names],
                                       [float(right[k]) for k in names],atol=1.e-12,rtol=0.)
    verify(registered,records,['loss','rival_loss','gain','min_omit','lower95','upper95','lower975',
                                'upper975','lower99375','upper99375'])
    verify(omissions,drops,['omitted','loss','best','gain'])
    limits,counts = select(d,losses,valid)
    output = {}
    for key,donor_loss in limits.items():
        stats,deletions = trial(W@donor_loss)
        output[key] = dict(choices=counts[key],intervals=stats,omissions=deletions)
    return output


def run(root,review_pin):
    lock = {line[66:]:line[:64] for line in (root/'choice.sha256').read_text().splitlines()}
    require(__debug__ and lock=={**{k:digest(REPO/k) for k in CODE},DOC:PLAN} and
            digest(REPO/DOC)==PLAN,'Supplement changed')
    review = score.record(root/'review.json',review_pin)
    issue = score.record(root/'issued.json',review['issue'])
    folder = root/'scores'
    ledger = score.record(folder/'assessment.json',review['assessment'])
    require(ledger['predictions']==review['issue'] and ledger['study']==999 and
            ledger['code']=={k:digest(REPO/k) for k in score.model.CODE},'Wrong comparison')
    masked = score.record(folder/'auxiliary.json',ledger['auxiliary_sha256'])
    def csv_rows(key):
        with gzip.open(score.checked(folder/(key+'.csv.gz'),ledger[key+'_sha256']),'rt') as f:
            return list(csv.DictReader(f))
    rows,drops = csv_rows('summary'),csv_rows('omissions')
    sets = score.model.sets
    previous = score.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    panels = {}
    for site in SITES:
        d,y,order,_ = sets.aligned(root,site,previous['sites'][site])
        W,_ = score.old.sampling.schedule(len(np.unique(d)))
        earlier = review['sites'][site]['field_sha256']
        rival = np.load(score.checked(root/(site+'_field.npy'),earlier))
        with np.load(score.checked(root/(site+'_pred.npz'),issue['sites'][site]['file'])) as f:
            np.testing.assert_equal(order,f['rows'])
            primary = .5*abs(f['pred'].transpose(1,0,2)-y[:,None]).sum(2)
            aux,valid = f['aux'],f['valid']
            rivals = np.concatenate([score.old_aux(root,site,f),aux[:,:,:-1]],2)
        require(rivals.shape[2]==45 and not aux[~valid].any(),'Auxiliary roster changed')
        best = (W@score.old.average(d,rivals.sum(1)/valid.sum(1,keepdims=True))).min(1)
        signed = masked['sites'][site]
        panels[site] = dict(TV=compare(site,d,primary[:,None],np.ones((len(d),1),bool),rival,
                                       rows,drops,'TV_limit'),
                            aux=compare(site,d,aux,valid,best,signed['intervals'],
                                        signed['omissions'],'aux_limit'))
    path = root/'choice.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,review=review_pin,study=999,names=issue['methods'],sites=panels),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
