import numpy as np
import pytest

from scripts.repeat_antibody_fit import grams,estimate,training_report
from scripts.repeat_surface_score import loss_table


def test_quadratic_score_matches_direct_integration():
    rng = np.random.default_rng(42)
    base = np.sort(rng.random((18,7,64)),axis=-1)
    terms = {'a':rng.normal(size=base.shape),'b':rng.normal(size=base.shape)}
    y = rng.integers(0,200,size=(18,7))
    weights = {k:rng.normal(size=7) for k in terms}
    g = grams(base,terms,y)
    assert g.shape==(7,3,3)
    pred = base+sum(terms[k]*v[None,:,None] for k,v in weights.items())
    np.testing.assert_allclose(estimate(g,list(terms),weights),loss_table(pred[None],y)[0])
    with pytest.raises(ValueError):
        grams(base,terms,y[:10])


def test_exclude_complete_source_when_estimating_transfer():
    groups = {}
    for site,slope in zip(('Xvir','NIH','Newcastle','MGB'),(.1,.2,.3,.4)):
        groups[site] = np.tile([[1.,slope],[slope,1.]],(3,7,1,1))
    first = training_report(['a'],groups)
    groups['MGB'][...,0,1] += .2
    second = training_report(['a'],groups)
    assert first['omitted']['MGB']==second['omitted']['MGB']
    assert first['omitted']['NIH']!=second['omitted']['NIH']
    assert first['deploy']!=second['deploy']
    with pytest.raises(ValueError):
        training_report(['a'],{'Xvir':groups['Xvir'],'NIH':groups['NIH']})
