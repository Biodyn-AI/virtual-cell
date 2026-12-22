"""998. Hindsight lower bound for selectors of the frozen growth adjustments."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts.systems_growth_copula_verify import ISSUED,OUT,v


def crossing(e,d,w,target):
    # The sum of clipped improvements is piecewise linear. Sweep thresholds
    # where a well has already reached its own target and its slope disappears.
    initial = float(w@e)
    active = d>0.
    if initial<=target:
        return 0.
    floor = float(w[~active]@e[~active])
    if floor>target+1.e-13 or not active.any():
        return None
    d,w,e = d[active],w[active],e[active]
    ratio = e/d
    order = np.argsort(ratio)
    breaks = ratio[order]
    remaining = np.cumsum((d*w)[order[::-1]],dtype=np.longdouble)[::-1]
    chunks = np.diff(np.r_[0.,breaks])*remaining
    change = np.r_[0.,np.cumsum(chunks)]
    goal = initial-target
    k = np.searchsorted(change,goal)
    if k==len(change):
        return float(breaks[-1])
    start = breaks[k-2] if k>1 else 0.
    return float(start+(goal-change[k-1])/remaining[k-1])


def bound(y,base,p,w,target):
    lo = np.minimum(base,p.min(1))
    hi = np.maximum(base,p.max(1))
    d = np.where(y>base,hi-base,np.where(y<base,base-lo,0.))
    e = np.abs(y-base)
    lower = lambda f:float(w@np.maximum(e-f*d,0.))
    projected = float(w@abs(y-y.clip(lo,hi)))
    check = v.near(lower(1.),projected)
    scale = crossing(e,d,w,target)
    floor = float(w@(e*(d==0)))
    if scale is not None and scale>0.:
        left,right = 0.,float(np.max(e[d>0.]/d[d>0.]))*2.
        for _ in range(100):
            mid = (left+right)*.5
            if lower(mid)<=target:
                right = mid
            else:
                left = mid
        check = max(check,v.near(right,scale),v.near(lower(scale),target))
    return dict(unit_error=projected,reachable_weight=float(w[d>0].sum()),floor=floor,
                tie_multiplier=scale,best_gain=lower(0.)-projected,gap_to_prior=projected-target,
                max_check_error=check)


def run(issued,scored):
    score = json.loads(v.checked(OUT/'scores/summary.json',scored).read_text())
    new = json.loads(v.checked(OUT/'issued/issued.json',issued).read_text())
    old = OUT.with_name('2026-12-19-systems-growth-calibration')/'issued'
    before = json.loads(v.checked(old/'issued.json',ISSUED).read_text())
    assert score['study']==new['study']==998 and score['issued']==issued and new['parent']==ISSUED
    panels = {}
    for site in ('FF','FG'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(rows.center,z['ids'])
            y = z['values']
        with np.load(v.checked(OUT/'issued'/file,new['files'][file])) as z:
            np.testing.assert_array_equal(rows.center,z['ids'])
            assert z['names'][-1]=='copula998'
            p = z['values']
        with np.load(v.checked(old/file,before['files'][file])) as z:
            np.testing.assert_array_equal(rows.center,z['ids'])
            a = z['values'][:,z['names'].tolist().index('midpoint992')]
        multiple = rows.groupby('pair').line.transform('nunique')>1
        for view in ('date','experiment','single','multiple'):
            keep = dict(single=~multiple,multiple=multiple).get(view,np.ones(len(y),bool))
            r = rows[keep]
            w = (1./r.groupby('pair').pair.transform('size')/r.pair.nunique()).to_numpy()
            key = site+'_'+view
            saved = score['panels'][key]
            prev = saved['groups']['previous']['mae']
            initial = float(w@abs(y[keep]-a[keep]))
            v.near(initial,saved['groups']['midpoint992']['mae'])
            actual = float(w@abs(y[keep]-p[keep,-1]))
            v.near(actual,saved['mae'])
            panels[key] = dict(midpoint=initial,nominee=actual,leader=prev,observed_gain=initial-actual,
                    single=bound(y[keep],a[keep],p[keep,-1:],w,prev),
                    all=bound(y[keep],a[keep],p[keep],w,prev))
            print(key,'necessary',initial-prev,'observed',initial-actual,'best',panels[key]['all'])
    with (OUT/'envelope.json').open('x') as out:
        json.dump(dict(study=998,issued=issued,scores=scored,panels=panels),out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    run(*sys.argv[1:])
