"""906 paired diagnostics. Only archived forecasts and scored contrasts."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts.systems_growth_surface_contrast import contrast, checked

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-heterogeneity')


def paired(z):
    return dict(neural=contrast(z,'visible906','hidden906'),
                tree=contrast(z,'tree906','tree_raw906'))


def run(pin):
    scores = json.loads(checked(OUT/'scores/summary.json',pin).read_text())
    issued = json.loads(checked(OUT/'issued/issued.json',scores['issued']).read_text())
    assert __debug__ and issued['study']==scores['study']==906
    contrasts,support,contributions = {},{},{}
    for file,digest in scores['files'].items():
        with np.load(checked(OUT/'scores'/file,digest)) as z:
            contrasts[file[:-4]] = paired(z)
    for site in ('FF','FG'):
        full = scores['panels'][site+'_date']
        parts = {}
        for k in ('single','multiple'):
            sub = scores['panels'][site+'_'+k]
            parts[k] = sub['groups']['susceptibility897']['gain']*sub['pairs']/full['pairs']
        np.testing.assert_allclose(sum(parts.values()),full['groups']['susceptibility897']['gain'],atol=1.e-10)
        contributions[site] = parts
        for phase in ('held','development'):
            key = site+'_'+phase+'.npz'
            with np.load(checked(OUT/'issued'/key,issued['files'][key])) as z:
                history,bank = z['support'],z['features']
                keep = bank[0,:,-1]>0
                support[key[:-4]] = dict(folds=np.bincount(z['fold'][:len(history)]).tolist(),
                    available=int(keep.sum()),missing=int((~keep).sum()),
                    donors=float(np.median(bank[0,keep,-1])),effective=float(np.median(bank[0,keep,-2])),
                    absolute_scale_effect=float(np.mean(abs(bank[0,keep,5]-bank[1,keep,5]))))
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(dict(study=906,scores=pin,support=support,panels=contrasts,contributions=contributions),
                  out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    run(sys.argv[1])
