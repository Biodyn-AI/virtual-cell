"""1009. Necessary performance conditions for the direction of a common share transfer."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np

from scripts import systems_citrate_thresholds_score as score
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

PLAN = '2d822e820f46e0ab6191f15328e0338b43e059b832f8caa27bed3bc6adf13600'
DOC = 'docs/systems_citrate_thresholds_limit_plan.md'
CODE = ('scripts/systems_citrate_thresholds_limit.py','tests/test_systems_citrate_thresholds_limit.py')
KEYS = ('full','no_deletions','unlock','any')


def optimum(error,mass,shares,direction,unlock):
    """Allocate mass in increasing marginal-cost order from the lower bounds."""
    allowed = (direction==0)&unlock
    lo = np.where((direction<0)|allowed,-shares.min(0),0.)
    hi = np.where((direction>0)|allowed,1.-shares.max(0),0.)
    knots = np.sort(np.vstack([lo,np.clip(-error/mass[:,None],lo,hi),hi]),axis=0)
    width = np.diff(knots,axis=0)
    center = (knots[1:]+knots[:-1])/2
    sign = np.sign(error[:,None,:]+mass[:,None,None]*center)
    slope = (mass[:,None,None]*sign).sum(0)
    chosen = lo.copy()
    missing = -chosen.sum()
    for b in np.argsort(slope,axis=None,kind='stable'):
        i,j = divmod(int(b),6)
        take = min(missing,width[i,j])
        chosen[j] += take
        missing -= take
    require(abs(chosen.sum())<1.e-12 and np.min(shares+chosen)>=-1.e-12 and
            np.max(shares+chosen)<=1.+1.e-12,'Invalid common change')
    return float(.5*abs(error+mass[:,None]*chosen).sum(1).mean())


def panel(root,site,d,y,latest,ledger,review,registered):
    with np.load(score.checked(root/(site+'_pred.npz'),latest['file'])) as f:
        changes = f['changes']
        mass = f['pred'][-1].sum(1)
    with np.load(score.checked(root/'scores'/(site+'_new.npz'),ledger['panels'][site]['file'])) as f:
        require(f['names'][0]=='redistribute/diagonal','Invalid starting estimate')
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
        signs = np.sign(np.where(abs(changes[:,ix[0]])>=1.e-12,changes[:,ix[0]],0.))
        anchor = (e[ix,0]+y[ix])/mass[ix,None]
        for j,(move,unlock) in enumerate([(signs[-1],False),(signs[0],False),(signs[-1],True),
                                           (np.zeros(6),True)]):
            loss[k,j] = optimum(e[ix,0],mass[ix],anchor.clip(0.,1.),move,unlock)
        actual = .5*abs(e[ix][:,[-1,-8]]).sum(2).mean(0)
        require(np.all(loss[k,:2]<=actual+1.e-12) and loss[k,2]<=loss[k,0]+1.e-12 and
                loss[k,3]<=loss[k].min()+1.e-12 and (len(ix)>1 or loss[k,3]<1.e-12),'Invalid limits')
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
    require(ledger['predictions']==review['issue'] and ledger['study']==1009 and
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
        json.dump(dict(plan=PLAN,review=review_pin,study=1009,sites=sites,feasible=feasible,
                       scope='Answer-aware bounds outside all rankings'),out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
