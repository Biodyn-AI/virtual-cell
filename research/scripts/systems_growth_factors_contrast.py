"""921 paired diagnostics. Only archived forecasts and scored contrasts."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts.systems_growth_surface_contrast import contrast, checked

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-factors')


def paired(z):
    groups = z['groups'].tolist()
    offset = z['winners'].shape[1]
    def between(a,b):
        r = contrast(z,a,b)
        i,j = groups.index(a),groups.index(b)
        delta = z['fixed_draws'][:,j-offset]-z['fixed_draws'][:,i-offset]
        r['limits'] = {level:np.percentile(delta,[tail,100-tail]).tolist()
                       for level,tail in [('0.95',2.5),('0.975',1.25),('0.99375',.3125)]}
        n = len(z['omissions'])
        r['worst_deletion'] = float((z['gains'][1:n,j]-z['gains'][1:n,i]).min())
        return r
    return dict(neural=between('visible921','hidden921'),
                tree=between('tree921','tree_intercept921'))


def run(pin):
    scores = json.loads(checked(OUT/'scores/summary.json',pin).read_text())
    issued = json.loads(checked(OUT/'issued/issued.json',scores['issued']).read_text())
    assert __debug__ and issued['study']==scores['study']==921
    contrasts,support,contributions = {},{},{}
    for file,digest in scores['files'].items():
        with np.load(checked(OUT/'scores'/file,digest)) as z:
            contrasts[file[:-4]] = paired(z)
    for site in ('FF','FG'):
        full = scores['panels'][site+'_date']
        parts = {}
        for k in ('single','multiple'):
            sub = scores['panels'][site+'_'+k]
            parts[k] = sub['groups']['anchor']['gain']*sub['pairs']/full['pairs']
        np.testing.assert_allclose(sum(parts.values()),full['groups']['anchor']['gain'],atol=1.e-10)
        contributions[site] = parts
        for phase in ('held','development'):
            key = site+'_'+phase+'.npz'
            with np.load(checked(OUT/'issued'/key,issued['files'][key])) as z:
                history,bank = z['support'],z['features']
                keep = bank[0,:,-1]>0
                support[key[:-4]] = dict(folds=np.bincount(z['fold'][:len(history)]).tolist(),
                    available=int(keep.sum()),missing=int((~keep).sum()),
                    donors=float(np.median(bank[-1,keep,-1])),effective=float(np.median(bank[-1,keep,-2])),
                    factor_shift=float(np.median(abs(bank[-1,keep,4]))),
                    scale=float(np.median(bank[-1,keep,2])),uncertainty=float(np.median(bank[-1,keep,6])),
                    absolute_change=float(np.median(abs(bank[-1,keep,5]-bank[0,keep,5]))))
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(dict(study=921,scores=pin,support=support,panels=contrasts,contributions=contributions),
                  out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    run(sys.argv[1])
