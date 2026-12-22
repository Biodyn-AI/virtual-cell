"""897. Prespecified descriptive checks on signed predictions, profiles and paired draws."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts.systems_growth_surface_contrast import contrast, selected, checked

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-susceptibility')


def sensitivity(features,adjustment=None):
    matched = features[:,18]>=3
    x = features[matched]
    metrics = dict(unsupported=int((~matched).sum()),supported=len(x),lines=np.median(x[:,18]),
                   effective=np.median(x[:,15]),leverage=np.median(x[:,16]),
                   shift=np.median(abs(x[:,4])),loo_improvement=np.median(x[:,7]-x[:,10]))
    if adjustment is not None:
        metrics.update(supported_adjustment=np.mean(abs(adjustment[matched])),
                       missing_adjustment_max=np.max(abs(adjustment[~matched]),initial=0.))
        assert metrics['missing_adjustment_max']==0
    return metrics


def paired(z):
    return dict(neural=contrast(z,'visible897','hidden897'),
                tree=contrast(z,'tree897','tree_location897'))


def run(pin):
    assert __debug__
    scores = json.loads(checked(OUT/'scores/summary.json',pin).read_text())
    issued = json.loads(checked(OUT/'issued/issued.json',scores['issued']).read_text())
    assert issued['study']==scores['study']==897
    panels,terms = {},{}
    for file,digest in scores['files'].items():
        with np.load(checked(OUT/'scores'/file,digest)) as z:
            key = file[:-4]
            panels[key] = paired(z)
            panels[key]['leaders'] = selected(z,scores['panels'][key]['groups'])
    for site in ('FF','FG'):
        def load(key):
            return np.load(checked(OUT/'issued'/key,issued['files'][key]))
        with load(site+'.npz') as f:
            adjustment = (f['values'][:,0]-f['values'][:,1])/2
            ids = f['ids']
        for phase in ('held','development'):
            key = site+'_'+phase
            with load(key+'.npz') as z:
                if phase=='held':
                    np.testing.assert_array_equal(ids,z['ids'])
                terms[key] = sensitivity(z['features'][0],adjustment if phase=='held' else None)
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(dict(study=897,scores=pin,support=terms,panels=panels),out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    run(sys.argv[1])
