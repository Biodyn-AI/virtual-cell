"""1004. Retrospective correction diagnostics and transfer of a selected negative control."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np

from scripts import systems_citrate_disagreement_score as score
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

PLANS = {
    'docs/systems_citrate_disagreement_support_plan.md':'94a0c0ed1cbb6ff7f4729a970bfc80d20965d4a0313de84a9abe49ee1ed3b3cc',
    'docs/systems_citrate_disagreement_rotation_plan.md':'8a3180dd70fb1e10fc65fb3b6c51055a640d0b5c2df19e6a18361771a11b76f7',
    'docs/systems_citrate_disagreement_rotation_diagnostic.md':'dfc193800cfe9ea5d0288c73df6785cc63139dda3de3b25aaf3cbc7f22a4bf5b',
}
CODE = ('scripts/systems_citrate_disagreement_support.py','tests/test_systems_citrate_disagreement_support.py')
average = score.old.average


def movement(before,after):
    contribution = (abs(before)-abs(after))/2
    favorable = np.maximum(0.,contribution)
    worse = np.maximum(0.,-contribution)
    crossed = before*after<0.
    net = contribution.sum(1)
    right = favorable.sum(1)
    wrong = (worse*~crossed).sum(1)
    overshoot = (worse*crossed).sum(1)
    np.testing.assert_allclose(right-wrong-overshoot,net,atol=1.e-14)
    return dict(gain=net,help=right,wrong=wrong,crossed=overshoot,distance=abs(after-before).sum(1)/2,
                **{'M'+str(i+1):part for i,part in enumerate(contribution.T)})


def split(d,before,after):
    def terms(err):
        combined = abs(average(d,err)).sum(1)/2
        all_rows = average(d,abs(err).sum(1))/2
        require(np.min(all_rows-combined)>=-1.e-13,'Negative excess')
        return np.stack([combined,all_rows-combined,all_rows])
    return dict(zip(('aggregate','excess','net'),terms(before)-terms(after),strict=True))


def rotation(d):
    actual,expected = [],[]
    for person in np.unique(d):
        training = d[d!=person]
        n = len(training)
        k = np.unique(training,return_counts=True)[1]
        actual.append(float((training==np.roll(training,1)).mean()))
        expected.append(float((k*(k-1)).sum()/(n*(n-1))))
    return dict(actual=actual,expected=expected)


def covariance(d,x,y,W):
    return W@average(d,x*y)-(W@average(d,x))*(W@average(d,y))


def panel(root,site,d,issue,ledger,review,points,previous):
    n = len(np.unique(d))
    W,freq = score.old.sampling.schedule(n)
    path = root/'scores'/(site+'_new.npz')
    with np.load(score.checked(path,ledger['panels'][site]['file'])) as f:
        names = f['names'].tolist()
        loss = f['loss']
        e = dict(zip(names,f['err'].transpose(1,0,2),strict=True))
    with np.load(score.checked(root/(site+'_pred.npz'),issue['sites'][site]['file'])) as f:
        support = f['support'][-1]
    require(names[-8:]==score.model.NAMES and np.isfinite(support).all(),'Wrong methods')
    full = names[-1]
    start,raw,main,shifted = [e[k] for k in (names[0],full+'/unattenuated',full,full+'/rotated')]
    upper = np.load(score.checked(root/(site+'_previous.npy'),review['sites'][site]['previous_file']))
    require(abs(upper[0]-float(previous['rival_loss']))<1.e-12,'Different prior winner')
    def summarize(values):
        intervals = {str(k):score.old.intervals(values[1+n:1+n+k],None) for k in (16384,65536)}
        if len(freq):
            intervals['exact'] = score.old.intervals(values[-len(freq):],freq)
        return dict(point=values[0],omissions=values[1:1+n].tolist(),intervals=intervals)
    drop = {}
    for key,err in [('raw',raw),('full',main),('rotated',shifted)]:
        drop[key] = {k:summarize(W@average(d,a)) for k,a in movement(start,err).items()}
    advance = movement(start,raw)['gain']
    drop['attenuation'] = summarize(W@average(d,movement(raw,main)['gain']))
    drop['covariance'] = summarize(covariance(d,support,advance,W))
    drop['support'] = summarize(W@average(d,support))
    breakdown = {}
    for key,base in [('primary',main),('anchor',start)]:
        breakdown[key] = {k:dict(**summarize(W@v),contributions=v.tolist()) for k,v in split(d,base,shifted).items()}
    require(loss.shape==(n,len(points)) and len(set(points))==len(points),'Incomplete mixture bank')
    contrasts = {}
    for name in ('individual','mixture'):
        def forecast(method):
            if name=='individual':
                return method
            return 'mix25(proxy/adapt/condensation/0.5/0/0 | '+method+')'
        trial = W@loss[:,points.index(forecast(full+'/rotated'))]
        aligned = forecast(full)
        for key,z,winner,num in [('previous',upper,previous['winner'],int(previous['competitors'])),
                                 ('aligned',W@loss[:,points.index(aligned)],aligned,1)]:
            intervals,omissions = score.old.contrast(site,'rotation','field',trial,z,n,freq,winner,num)
            contrasts[name+'_'+key] = dict(intervals=intervals,omissions=omissions)
    return dict(changes=drop,breakdown=breakdown,order=rotation(d),contrasts=contrasts)


def run(root,review_pin):
    lock = {line[66:]:line[:64] for line in (root/'support.sha256').read_text().splitlines()}
    require(__debug__ and lock=={**{k:digest(REPO/k) for k in CODE},**PLANS} and
            all(digest(REPO/k)==v for k,v in PLANS.items()),'Unregistered analysis')
    review = score.record(root/'review.json',review_pin)
    issue = score.record(root/'issued.json',review['issue'])
    folder = root/'scores'
    ledger = score.record(folder/'assessment.json',review['assessment'])
    require(ledger['predictions']==review['issue'] and ledger['study']==1004 and
            ledger['code']=={k:digest(REPO/k) for k in score.model.CODE},'Wrong comparison')
    def records(key):
        with gzip.open(score.checked(folder/(key+'.csv.gz'),ledger[key+'_sha256']),'rt') as f:
            return list(csv.DictReader(f))
    points,summary = records('points'),records('summary')
    sets = score.model.sets
    inputs = score.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)['sites']
    sites = {}
    for site in SITES:
        d,_,_,_ = sets.aligned(root,site,inputs[site])
        previous = next(z for z in summary if z['site']==site and z['comparison']=='previous')
        labels = [z['method'] for z in points if z['site']==site]
        sites[site] = panel(root,site,d,issue,ledger,review,labels,previous)
    out = root/'support.json'
    with out.open('x') as f:
        json.dump(dict(study=1004,plans=PLANS,review=review_pin,sites=sites),f,indent=2,allow_nan=False)
    print(digest(out))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
