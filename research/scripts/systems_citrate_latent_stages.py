"""Descriptive decomposition after 975 scoring. No new fits or decisions."""
from pathlib import Path
import csv
import gzip
import json
import runpy
import sys
import numpy as np

from scripts import systems_citrate_latent_score as score
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

ASSESSMENT = 'b959fdbf9c513f86f41b104797f289ac83d16448df5f4f744d9d84c666ae8ada'
VERIFY = '961dba10bbb191e313a1690c5772ddfddfbe5725a0edbd43e71e6eb413aa7752'
PLAN = '5718578f1627606c6e63377c92e3c336d94ecb47c781c39e710ce8b0f6217fb2'
STAGES = ('calibration','coordinates','total')
PAIRS = ((0,1),(1,2),(0,2))


def decompose(d,values):
    people = score.old.average(d,values)
    n = len(people)
    W,freq = score.old.sampling.schedule(n)
    estimates = W@people
    anchor = estimates[:,0]
    require(anchor.min()>0,'Undefined relative change')
    report = dict(losses=estimates[0].tolist())
    for name,(i,j) in zip(STAGES,PAIRS,strict=True):
        change = estimates[:,i]-estimates[:,j]
        percent = 100.*change/anchor
        donor = people[:,i]-people[:,j]
        support = dict(positive=int(sum(donor>0)),tied=int(sum(donor==0)),negative=int(sum(donor<0)))
        omissions = [dict(omitted=k-1,absolute=change[k],percent=percent[k]) for k in range(1,n+1)]
        windows = [('sample',slice(n+1,n+1+b),None) for b in (16384,65536)]
        if len(freq):
            windows.append(('exact',slice(-len(freq),None),freq))
        limits = [dict(method=method,draws=len(change[s]),absolute=score.old.intervals(change[s],p),
                       percent=score.old.intervals(change[s],p,anchor[s])) for method,s,p in windows]
        report[name] = dict(absolute=change[0],percent=percent[0],people=support,
                            omissions=omissions,intervals=limits)
    return report


def review(v,d,values,report,references):
    # Rebuild the donor averages and interval limits through the independent verifier.
    x = v.grouped(d,values)
    H,count = v.schedule(len(x))
    projected = H@x
    v.close(projected[0],report['losses'])
    v.close(projected[0],references)
    steps = np.column_stack([-np.diff(projected,axis=1),projected[:,0]-projected[:,2]])
    v.close(steps[:,0]+steps[:,1],steps[:,2])
    for key,gain in zip(STAGES,steps.T,strict=True):
        entry = report[key]
        for metric,arr in [('absolute',gain),('percent',100*gain/projected[:,0])]:
            v.close([entry[metric],*[r[metric] for r in entry['omissions']]],arr[:1+len(x)],1.e-9)
            for interval in entry['intervals']:
                exact = interval['method']=='exact'
                selected = arr[-len(count):] if exact else arr[1+len(x):1+len(x)+interval['draws']]
                v.close(v.bounds(selected,count if exact else None),
                        [interval[metric][k] for k in v.LEVELS],1.e-9)


def run(root):
    require(digest(REPO/'docs/systems_citrate_latent_stages_plan.md')==PLAN,'Incorrect diagnostic plan')
    archive = score.record(root/'scores/assessment.json',ASSESSMENT)
    issue = score.record(root/'issued.json',archive['predictions'])
    masked = score.record(root/'scores/auxiliary.json',archive['auxiliary_sha256'])
    replay = runpy.run_path(str(score.checked(root/'verify.py',VERIFY)))
    v = replay['v']
    original = replay['OLDER']
    manifest = v.record(original/'history.json','2760989673060b4d5921ea635e4a5d87d5269cc26a1245b5b21e0ae701f2876f')
    with gzip.open(score.checked(root/'scores/summary.csv.gz',archive['summary_sha256']),'rt') as f:
        summary = list(csv.DictReader(f))
    sites = {}
    for site in SITES:
        with np.load(v.checked(original/(site+'_prior.npz'),manifest['sites'][site]['file'])) as f:
            d,rows = f['d'],f['rows']
        with np.load(v.checked(root/'scores'/(site+'_new.npz'),archive['panels'][site]['file'])) as f:
            names = f['names'].tolist()
            ix = [names.index(k) for k in ('redistribute/diagonal','latent975/intercept','latent975')]
            primary = np.abs(f['err'][:,ix]).sum(2)*.5
        with np.load(v.checked(root/(site+'_pred.npz'),issue['sites'][site]['file'])) as f:
            np.testing.assert_array_equal(rows,f['rows'])
            loss = np.concatenate([score.old_aux(root,site,f),f['aux']],axis=2)
            ix = [masked['order'].index(k) for k in ('full969','intercept','full')]
            shape = loss[:,:,ix].sum(1)/f['valid'].sum(1)[:,None]
        sites[site] = {}
        for task,values,entries,anchor,control in (
                ('citrate',primary,summary,'redistribute/diagonal','latent975/intercept'),
                ('shape',shape,masked['sites'][site]['intervals'],'full969','intercept')):
            source = {r['comparison']:r for r in entries if r['site']==site}
            point = [source[anchor]['rival_loss'],source[control]['rival_loss'],source[anchor]['loss']]
            report = decompose(d,values)
            review(v,d,values,report,point)
            sites[site][task] = report
    path = root/'stages.json'
    with path.open('x') as out:
        print(json.dumps(dict(post_hoc=True,assessment=ASSESSMENT,plan=PLAN,
                              code=digest(Path(__file__)),sites=sites),indent=2,allow_nan=False),file=out)
    print(digest(path))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
