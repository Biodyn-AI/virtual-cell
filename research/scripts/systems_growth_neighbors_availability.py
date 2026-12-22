"""984. Descriptive partition of the registered movement using unchanged weights."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.systems_growth_neighbors_verify import OUT,v

ISSUE = 'c745d122572fd3b3d5342c9fc34abfe793cfb3e69c24aaae131255b2d33499c5'
SCORES = '648b6869961bc4158a0585ab5152df944efc1ab0acf36e66bb43b6b52eba530f'


def split(gain,number_selected):
    return gain[:,None]*np.column_stack([number_selected==0,number_selected>0])


def describe(site,issued,scores):
    key = site+'_date.npz'
    with np.load(v.checked(OUT/'scores'/key,scores['files'][key])) as z:
        j = z['groups'].tolist().index('switch984')
        short = z['gains'][:,j]
        fixed = z['fixed_draws'][:,j-z['winners'].shape[1]]
        omissions = z['omissions'].tolist()
    rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
    with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
        np.testing.assert_array_equal(rows.center,z['ids'])
        y = z['values']
    def source(name):
        return np.load(v.checked(OUT/'issued'/name,issued['files'][name]))
    with source(site+'_held.npz') as z,source(site+'.npz') as fit:
        np.testing.assert_array_equal(rows.center,fit['ids'])
        np.testing.assert_array_equal(rows.center,z['ids'])
        feature = z['features'][-1]
        k = feature[:,12]
        assert not np.any(feature[k==0])
        start,pred = fit['values'][:,-2:].T
    gain = abs(start-y)-abs(pred-y)
    terms = split(gain,k)
    tags,w = v.deletions(rows,'date')
    assert tags==omissions
    def draws(n):
        return np.concatenate([block@terms for block in v.sampling(rows,'date',n)])
    omitted = w@terms
    quick = draws(2048)
    long = draws(32768)
    direct = pd.DataFrame(terms).groupby(rows.pair.to_numpy()).mean().mean().to_numpy()
    v.near(direct,omitted[0])
    reports = dict(short_error=v.near(np.vstack([omitted,quick]).sum(1),short),
                   long_error=v.near(long.sum(1),fixed))
    for j,key in enumerate(('absent','available')):
        mask = k==0 if not j else k>0
        reports[key] = dict(wells=int(mask.sum()),pairs=int(rows.loc[mask,'pair'].nunique()),
            weight=float(w[0]@mask),median_absolute_movement=float(np.median(abs(pred-start)[mask])),
            contribution=float(direct[j]),short_97_5=np.percentile(quick[:,j],[1.25,98.75]).tolist(),
            long_97_5=np.percentile(long[:,j],[1.25,98.75]).tolist(),
            positive=int((omitted[1:,j]>0).sum()),omissions=len(tags)-1,
            minimum=float(omitted[1:,j].min()),maximum=float(omitted[1:,j].max()))
    return reports


if __name__=='__main__':
    assert __debug__
    issued = json.loads(v.checked(OUT/'issued/issued.json',ISSUE).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',SCORES).read_text())
    assert scores['issued']==ISSUE and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    comparison = {s:describe(s,issued,scores) for s in ('FF','FG')}
    record = dict(study=984,post_hoc=True,issue=ISSUE,scores=SCORES,panels=comparison,
                  code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    file = OUT/'availability.json'
    with file.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print(hashlib.sha256(file.read_bytes()).hexdigest())
