"""Exploratory equal-site point bound on the cost of one common coefficient vector."""
import json
from pathlib import Path
import numpy as np
from scripts import growth1069 as study
from scripts import growth1069_verify as check


def combine(sites):
    weights = []
    for _,pair in sites:
        _,idx,n = np.unique(pair,return_inverse=True,return_counts=True)
        weights.append(.5/len(n)/n[idx])
    return np.split(np.vstack([x for x,_ in sites]),[3,6],axis=1),np.concatenate(weights)[None,:]


def joint():
    assert __debug__
    receipt = json.loads((study.OUT/'verification.json').read_text())
    summary = json.loads(check.v.checked(study.OUT/'summary.json',receipt['summary']).read_text())
    sites,independent,original = [],[],[]
    for site in ('FF','FG'):
        rows = study.base.roster(site,'held')
        with np.load(check.v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(rows.center,z['ids'])
            y = z['values']
        b,c,n,_ = study.features(site,rows)
        sites.append((np.column_stack([b-y[:,None],c,n]),rows.pair.to_numpy()))
        independent.append(check.from_inputs(site,rows,y)[0])
        original.append(study.old.omissions(rows,'date')[1][0])
    groups,w = combine(sites)
    lo,hi,s,m = study.bracket(groups,w,4096)
    with (study.OUT/'joint.npz').open('xb') as f:
        np.savez_compressed(f,signs=s,diagnostic_mix=m)
    with np.load(study.OUT/'joint.npz') as f:
        a,b = check.certify(np.vstack(independent),.5*np.hstack(original)[None,:],
                            f['signs'],f['diagnostic_mix'])
    check.v.near(a,lo)
    check.v.near(b,hi)
    primary = [summary['panels'][s+'_date'] for s in ('FF','FG')]
    rival = np.mean([r['all']['rival'] for r in primary])
    lower,upper = lo[0]-study.TOL,hi[0]+study.TOL
    report = dict(study=1069,summary=receipt['summary'],source=study.base.digest(Path(__file__)),
                  joint=study.base.digest(study.OUT/'joint.npz'),floor=lower,feasible=upper,
                  rival_mean=rival,minimum_deficit=lower-rival,
                  penalty_floor=lower-np.mean([r['feasible'] for r in primary]),
                  penalty_ceiling=upper-np.mean([r['floor'] for r in primary]))
    study.archive.write(study.OUT/'joint.json',report)
    print(report)


if __name__=='__main__':
    joint()
