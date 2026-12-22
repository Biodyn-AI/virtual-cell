"""968 post hoc diagnostics for the direction of the issued correction."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scripts.systems_growth_surface_contrast import contrast, selected, checked
from scripts.systems_growth_recovery_verify import original

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-edges')


def diagnose(x,d,y,w):
    """Check a bounded weighted-median optimum against an independent solver."""
    assert (w>0.).all() and np.isclose(w.sum(),1.)
    def loss(t):
        return float(w@np.abs(x+t*d-y))
    slope = w@np.where(x==y,abs(d),np.sign(x-y)*d)
    used = d!=0.
    t = 0.
    if used.any():
        knots = (y[used]-x[used])/d[used]
        order = np.argsort(knots)
        mass = np.cumsum((abs(d[used])*w[used])[order])
        t = np.clip(knots[order[np.searchsorted(mass,.5*mass[-1])]],0.,1.)
    optimal = loss(t)
    raw,issued = loss(0.),loss(1.)
    numerical = minimize_scalar(loss,method='bounded',bounds=(0.,1.),options={'xatol':1.e-12})
    assert numerical.success
    np.testing.assert_allclose(optimal,min(numerical.fun,raw,issued),rtol=0.,atol=5.e-8)
    if slope>=0:
        np.testing.assert_allclose(optimal,raw,rtol=0.,atol=1.e-10)
    return dict(anchor_mae=raw,issued_mae=issued,gain=raw-issued,
                right_derivative=float(slope),oracle_gain=raw-optimal,
                median_absolute_move=float(np.median(abs(d))),
                fraction_better=float(w@(abs(x+d-y)<abs(x-y))))


def main(pin):
    report = json.loads(checked(OUT/'scores/summary.json',pin).read_text())
    issued = json.loads(checked(OUT/'issued/issued.json',report['issued']).read_text())
    assert __debug__ and report['study']==issued['study']==968
    panels,contributions = {},{}
    for site in ('FF','FG'):
        rows = pd.read_csv(original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as outcomes:
            np.testing.assert_array_equal(outcomes['ids'],rows.center)
            y = outcomes['values']
        filename = site+'.npz'
        with np.load(checked(OUT/'issued'/filename,issued['files'][filename])) as packet:
            np.testing.assert_array_equal(packet['ids'],rows.center)
            p = packet['values']
            np.testing.assert_allclose(packet['activation'][-1].T,p[:,:2],atol=1.e-10,rtol=0.)
            d = .5*(p[:,0]-p[:,1])
            anchor = p[:,-1]-d
        single = rows.groupby('pair').line.transform('nunique').to_numpy()==1
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            r = report['panels'][key]
            keep = {'single':single,'multiple':~single}.get(view,np.ones(len(y),bool))
            pairs = rows[keep].pair
            w = 1./pairs.groupby(pairs).transform('size').to_numpy()/pairs.nunique()
            assert r['pairs']==pairs.nunique() and r['wells']==len(pairs)
            check = diagnose(anchor[keep],d[keep],y[keep],w)
            np.testing.assert_allclose([check['gain'],check['issued_mae']],
                   [r['groups']['coverage']['gain'],r['mae']],rtol=0.,atol=1.e-10)
            file = key+'.npz'
            with np.load(checked(OUT/'scores'/file,report['files'][file])) as scores:
                z = dict(scores)
            panels[key] = dict(neural=contrast(z,'visible968','hidden968'),
                               tree=contrast(z,'tree968','tree_center968'),
                               leaders=selected(z,r['groups']),direction=check)
        primary = report['panels'][site+'_date']
        contributions[site] = {}
        for name in ('coverage','center968'):
            terms = {}
            for view in ('single','multiple'):
                part = report['panels'][site+'_'+view]
                terms[view] = part['groups'][name]['gain']*part['pairs']/primary['pairs']
            np.testing.assert_allclose(sum(terms.values()),primary['groups'][name]['gain'],atol=1.e-10,rtol=0.)
            contributions[site][name] = terms
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(dict(post_hoc=True,study=968,scores=pin,panels=panels,
                       contributions=contributions),out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(sys.argv[1])
