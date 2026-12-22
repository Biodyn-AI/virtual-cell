"""Descriptive only. Reuse 906 paired differences without reopening observations."""
from pathlib import Path
import json
import numpy as np
from scripts.systems_growth_surface_contrast import contrast, selected, checked

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-heterogeneity')
PIN = '3ed00b2f47204d90325a4c7b39a455c5a19fc60479b02b181a3ab38ddd5f6b8f'


def previous(z,key):
    labels = z['groups'].tolist()
    a,b = labels.index('previous'),labels.index(key)
    delta = z['gains'][:,a]-z['gains'][:,b]
    n = len(z['omissions'])
    return dict(gain=delta[0],valid=len(delta)-n,interval97_5=np.percentile(delta[n:],[1.25,98.75]).tolist(),
                worst_deletion=delta[1:n].min(),negative=int(np.sum(delta[1:n]<=0)))


def main():
    report = json.loads(checked(OUT/'scores/summary.json',PIN).read_text())
    assert __debug__ and report['study']==906
    observations = {}
    for file,pin in report['files'].items():
        key = file[:-4]
        with np.load(checked(OUT/'scores'/file,pin)) as f:
            z = dict(f)
        groups = report['panels'][key]['groups']
        leaders = selected(z,groups)
        raw = previous(z,'raw906')
        chosen = previous(z,'expanded_winner')
        np.testing.assert_allclose(raw['gain'],groups['previous']['mae']-groups['raw906']['mae'],atol=1.e-10)
        np.testing.assert_allclose(chosen['gain'],leaders['gain'],atol=1.e-10)
        observations[key] = dict(leaders=leaders,raw_previous=raw,selected_previous=chosen,
                                 raw_fixed=contrast(z,'raw906','susceptibility897'))
    with (OUT/'posthoc.json').open('x') as out:
        json.dump(dict(post_hoc=True,study=906,scores=PIN,panels=observations),out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
