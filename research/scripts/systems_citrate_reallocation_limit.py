"""1018. Compare directional limits with and without separate tumor corrections."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np

from scripts import systems_citrate_reallocation_score as score
from scripts.systems_citrate_thresholds_limit import optimum
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

PLAN = '7e89549430c949f42c88f43d66cb16125c0334f333b7447fa5742e7c641dfd19'
DOC = 'docs/systems_citrate_reallocation_limit_plan.md'
CODE = ('scripts/systems_citrate_thresholds_limit.py','scripts/systems_citrate_reallocation_limit.py','tests/test_systems_citrate_reallocation_limit.py')
KEYS = ('full','opposite','pooled_sign','pooled_common')


def sample_limit(error,direction):
    # Every unit of TV removed needs a permitted excess and deficit.
    extra = np.where(direction<0,np.maximum(error,0.),0.).sum(1)
    needed = np.where(direction>0,np.maximum(-error,0.),0.).sum(1)
    return np.maximum(0.,.5*abs(error).sum(1)-np.minimum(extra,needed))


def limits(error,mass,shares,full,pooled):
    def signs(x):
        return np.sign(np.where(abs(x)<1.e-12,0.,x))
    nominee,common = signs(full),signs(pooled)
    require(np.all(common==common[0]),'Inconsistent pooled signs')
    result = [sample_limit(error,s).mean() for s in (nominee,-nominee,common)]
    return np.array([*result,optimum(error,mass,shares,common[0],False)])


def panel(root,site,d,y,latest,ledger,review,registered):
    with np.load(score.checked(root/(site+'_pred.npz'),latest['file'])) as f:
        changes = f['changes']
        mass = f['pred'][-1].sum(1)
    with np.load(score.checked(root/'scores'/(site+'_new.npz'),ledger['panels'][site]['file'])) as f:
        index = f['names'].tolist().index('redistribute/diagonal')
        e = f['err']
        rivals = f['loss'][:,:int(f['eligible'])]
    users = np.unique(d)
    W,freq = score.old.sampling.schedule(len(users))
    before = np.load(score.checked(root/(site+'_previous.npy'),review['previous_file']))
    best = np.minimum(before,score.old.verified_minimum(rivals,W))
    require(abs(best[0]-float(registered['rival_loss']))<1.e-12,'Different point leader')
    loss = np.zeros((len(users),4))
    for k,user in enumerate(users):
        ix = np.flatnonzero(d==user)

        anchor = (e[ix,index]+y[ix])/mass[ix,None]
        loss[k] = limits(e[ix,index],mass[ix],anchor.clip(0.,1.),changes[-1,ix],changes[1,ix])
        actual = .5*abs(e[ix][:,[-1,-7]]).sum(2).mean(0)
        base = .5*abs(e[ix,index]).sum(1).mean()
        require(np.all(loss[k,[0,3]]<=actual+1.e-10) and loss[k,2]<=loss[k,3]+1.e-10
                and loss[k].max()<=base+1.e-10,'Invalid directional limits')
    output = {}
    for key,trial in zip(KEYS,loss.T,strict=True):
        intervals,omissions = score.old.contrast(site,'TV','field',W@trial,best,len(users),freq,
                        registered['winner'],int(registered['competitors']))
        output[key] = dict(intervals=intervals,omissions=omissions)
    return output


def run(root,review_pin):
    score.torch.set_num_threads(1)
    lock = {line[66:]:line[:64] for line in (root/'limit.sha256').read_text().splitlines()}
    require(__debug__ and lock=={**{k:digest(REPO/k) for k in CODE},DOC:PLAN} and
            digest(REPO/DOC)==PLAN,'Supplement changed')
    review = score.record(root/'review.json',review_pin)
    issue = score.record(root/'issued.json',review['issue'])
    folder = root/'scores'
    ledger = score.record(folder/'assessment.json',review['assessment'])
    require(ledger['predictions']==review['issue'] and ledger['study']==1018 and
            ledger['code']=={k:digest(REPO/k) for k in score.model.CODE},'Wrong comparison')
    with gzip.open(score.checked(folder/'summary.csv.gz',ledger['summary_sha256']),'rt') as f:
        summary = list(csv.DictReader(f))
    sets = score.model.sets
    inputs = score.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)['sites']
    sites = {}
    for site in SITES:
        d,y,_,_ = sets.aligned(root,site,inputs[site])
        registered = next(z for z in summary if z['site']==site and z['comparison']=='field')
        sites[site] = panel(root,site,d,y,issue['sites'][site],ledger,review['sites'][site],registered)
    feasible = {k:score.old.decision([z for site in sites.values() for z in site[k]['intervals']],
                                     ['field']) for k in KEYS}
    path = root/'limit.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,review=review_pin,study=1018,sites=sites,feasible=feasible,
                       scope='Answer-aware bounds outside all rankings'),out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
