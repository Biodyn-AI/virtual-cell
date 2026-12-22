"""One pointwise rule, independent of site, query order and other query composition."""
import numpy as np
from scripts import growth1057 as model
from scripts import growth1057_verify as check


def test_singleton_and_reordered_forecasts_are_identical():
    rng = np.random.default_rng(1057)
    components = rng.normal(40.,12.,size=(13,3))
    singles = rng.normal(75.,20.,size=(13,2))
    raw = rng.normal(size=(13,8))
    ref = components.mean(1)
    result = model.compose(components,singles,raw,ref)
    np.testing.assert_array_equal(result[:,0],ref)
    np.testing.assert_allclose(result[:,-1]-ref,raw[:,7]-raw[:,0])
    order = np.array([4,8,2,2,1])
    for ix in [order,[5]]:
        parts = [a[ix] for a in (components,singles,raw,ref)]
        np.testing.assert_array_equal(result[ix],model.compose(*parts))
    np.testing.assert_allclose(result,check.independent(components,singles,raw,ref))


def test_model_input_has_no_site_and_no_neighboring_queries():
    singles = np.array([[80.,90.],[-20.,60.],[125.,80.]])
    terms = np.array([[0.,30.,60.],[90.,60.,30.],[80.,80.,80.]])
    raw = np.tile(np.arange(8.),(3,1))
    result = model.compose(terms,singles,raw,np.full(3,50.))
    np.testing.assert_allclose(result[:,0],[30.,60.,80.])
    np.testing.assert_allclose(result[:,-1],[37.,67.,87.])
    np.testing.assert_allclose(result[:,5],[72.,-20.,80.])
    np.testing.assert_allclose(result[:,6],[79.,-13.,87.])
    np.testing.assert_allclose(result[:,7],[32.45,62.45,82.45])
    np.testing.assert_allclose(result[:,8],[32.,62.,82.])


def test_controlled_gain_decision_separate_from_field():
    panels = {site+'_'+view:dict(groups={'plain1057':dict(negative=0,
                 fixed_ci={'0.975':[.01,.03]})})
                 for site in ('FF','FG') for view in ('date','single','multiple')}
    panels['FG_single']['groups']['plain1057']['negative'] = 1
    panels['FF_multiple']['groups']['plain1057']['fixed_ci']['0.975'][0] = 0.
    assert model.incremental(panels)==dict(date=True,single=False,multiple=False)
