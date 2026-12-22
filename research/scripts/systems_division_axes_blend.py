"""Descriptive decomposition of the previously selected Clemson mixture."""
import json
from pathlib import Path
import numpy as np
from scripts import systems_division_axes as m
from scripts import systems_division_renewal_score as score

PLAN = '2da2afed4ed6a6bbc059ba608f4799b9cd077754192543e64d9ec685d4232497'
SCORES = '8844fdfc790f659e3d1b90a01be37b25841d14041562290d6d891bcf50c3b9b5'
NAMES = ['robust_cool','axes_average','robust_cool+axes_average']


def decompose(a,b,mixed):
    squared = 2*(a+b-2*mixed)
    assert np.min(squared)>=-1.e-12
    return dict(disagreement=squared,slope=b-a-squared,gain=a-mixed,
                diversity=.25*squared,difference=.5*(a-b))


def paired(values,weights,mass):
    omit = (values.sum()-values)/(len(values)-1)
    return dict(mean=float(values.mean()),limits=score.limits(weights@values,mass)['975'],
                omission=[float(omit.min()),float(omit.max())])


def run():
    base = m.HOME/'assessment'
    m.b.checked(Path('docs/systems_division_axes_blend_plan.md'),PLAN)
    receipt = json.loads(m.b.checked(base/'scores.json',SCORES).read_bytes())
    summary = {}
    for site,entry in receipt['panels'].items():
        for mask,panel in entry.items():
            name = site+'_'+mask+'.npz'
            packet = m.b.load(m.b.checked(base/name,receipt['files'][name]))
            cols = packet['labels'].tolist()
            a,b,mix = packet['loss'][:,[cols.index(k) for k in NAMES]].T
            np.testing.assert_allclose([a.mean(),b.mean()],[panel['comparisons'][k]['brier'] for k in NAMES[:2]],
                                       rtol=0.,atol=2.e-13)
            if (site,mask)==('Clemson20','all'):
                assert panel['comparisons']['full']['winner']==NAMES[2]
                assert abs(mix.mean()-panel['comparisons']['full']['brier'])<1.e-13
            parts = decompose(a,b,mix)
            weights,mass = score.draws(len(a))
            summary[name] = {k:paired(v,weights,mass) for k,v in parts.items()}
            summary[name]['brier'] = dict(zip(NAMES,[a.mean(),b.mean(),mix.mean()]))
    print(m.save(m.HOME/'blend.json',dict(plan=PLAN,scores=SCORES,panels=summary)))


if __name__=='__main__':
    run()
