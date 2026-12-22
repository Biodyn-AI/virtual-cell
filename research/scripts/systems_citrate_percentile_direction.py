"""985 supplementary historical limits. These calculations use the answers."""
from pathlib import Path
import csv
import gzip
import json
import runpy
import sys
import numpy as np

from scripts import systems_citrate_percentile_score as score
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

PLAN = '6bc2409035620b00a5ce11118730ab930537de87521c1f2b54e99c32dfddb4d3'
VERIFY = '032019ee65c29919838f0bb2e5b0d59a027c6bc30c3eb0a482758c2d4fb271ca'


def envelope(d,start,end,W):
    """Absolute error is linear between channel zero crossings."""
    delta = end-start
    roots = np.divide(-start,delta,out=np.zeros_like(start),where=delta!=0)
    grid = np.unique(np.r_[0.,roots.clip(0.,1.).ravel(),1.])
    loss = .5*np.abs(start[:,None]+grid[None,:,None]*delta[:,None]).sum(2)
    per_person = score.old.average(d,loss)
    joint,slopes = np.zeros((2,len(W)))
    def earliest(table):
        return grid[(table<=table.min(1,keepdims=True)+1.e-14).argmax(1)]
    for k in range(0,len(W),512):
        sl = slice(k,k+512)
        table = W[sl]@per_person
        joint[sl] = table.min(1)
        slopes[sl] = earliest(table)
    return joint,W@score.old.average(d,loss.min(1)),slopes,earliest(loss)


def recheck(d,start,end,W,joint,free):
    """Independently choose weighted medians and recompute the TV at those fractions."""
    _,group,size = np.unique(d,return_inverse=True,return_counts=True)
    a = start.ravel()
    step = (end-start).ravel()
    knots = np.zeros_like(step)
    change = np.flatnonzero(step)
    knots[change] = -a[change]/step[change]
    order = np.argsort(knots)
    def optimum(weights):
        mass = weights[:,order]*np.abs(step[order])
        cumulative = np.cumsum(mass,axis=1)
        med = np.argmax(cumulative>=.5*cumulative[:,[-1]],axis=1)
        slope = np.clip(knots[order[med]],0.,1.)
        return .5*np.einsum('ij,ij->i',weights,abs(a+slope[:,None]*step))
    width = start.shape[1]
    specimen = optimum(np.repeat(np.eye(len(d)),width,axis=1))
    discrepancy = 0.
    for k in range(0,len(W),512):
        sl = slice(k,k+512)
        tumor = W[sl,group]/size[group]
        common = optimum(np.repeat(tumor,width,axis=1))
        discrepancy = max(discrepancy,abs(common-joint[sl]).max(),abs(tumor@specimen-free[sl]).max())
    return float(discrepancy)


def run(root,pin):
    require(digest(REPO/'docs/systems_citrate_percentile_direction_plan.md')==PLAN,'Changed specification')
    replay = runpy.run_path(str(score.checked(root/'verify.py',VERIFY)))
    review = score.record(root/'review.json',pin)
    assessment = score.record(root/'scores/assessment.json',review['assessment'])
    checks = replay['v']
    original = replay['OLDER']
    manifest = checks.record(original/'history.json','2760989673060b4d5921ea635e4a5d87d5269cc26a1245b5b21e0ae701f2876f')
    with gzip.open(score.checked(root/'scores/summary.csv.gz',assessment['summary_sha256']),'rt') as f:
        field = {r['site']:r for r in csv.DictReader(f) if r['comparison']=='field'}
    panels = {}
    for site in SITES:
        with np.load(score.checked(original/(site+'_prior.npz'),manifest['sites'][site]['file'])) as f:
            d = f['d']
        n = len(np.unique(d))
        W,freq = score.old.sampling.schedule(n)
        matched = np.load(score.checked(root/(site+'_field.npy'),review['sites'][site]['field_sha256']))
        checks.close(matched[0],float(field[site]['rival_loss']))
        entry = assessment['panels'][site]
        with np.load(score.checked(root/'scores'/(site+'_new.npz'),entry['file'])) as f:
            errors = dict(zip(f['names'],f['err'].transpose(1,0,2),strict=True))
        site_report = {}
        for label,a,b in [('raw','redistribute/diagonal','percentile985/direct_curve'),
                          ('learned','percentile985/calibration','percentile985')]:
            left,right = errors[a],errors[b]
            shared,separate,slopes,choices = envelope(d,left,right,W)
            gap = recheck(d,left,right,W,shared,separate)
            require(gap<1.e-12 and np.all(shared>=separate-1.e-12),'Invalid line bound')
            detail = dict(start=a,end=b,fraction=slopes[0],omitted_fractions=slopes[1:n+1].tolist(),
                          start_count=int(sum(choices==0)),end_count=int(sum(choices==1)),
                          between=int(sum((choices>0)&(choices<1))),max_error=gap)
            for name,loss in [('common',shared),('separate',separate)]:
                stats,deleted = score.old.contrast(site,label+'_'+name,'field',loss,matched,n,freq,
                                                   field[site]['winner'],entry['field'])
                checks.close([r['gain'] for r in deleted],(matched-loss)[1:n+1])
                for row in stats:
                    k = row['draws']
                    exact = row['method']=='exact'
                    sl = slice(-k,None) if exact else slice(n+1,n+1+k)
                    relative = 100*(1.-row['margin']-loss[sl]/matched[sl])
                    checks.close(checks.bounds(relative,freq if exact else None),
                                 [row[tag+'_pct'] for tag in checks.LEVELS],1.e-9)
                detail[name] = dict(intervals=stats,omissions=deleted)
            site_report[label] = detail
        panels[site] = site_report
    file = root/'direction.json'
    with file.open('x') as out:
        print(json.dumps(dict(plan=PLAN,review=pin,code=digest(Path(__file__)),answer_dependent=True,
                              sites=panels),indent=2,allow_nan=False),file=out)
    print(digest(file))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
