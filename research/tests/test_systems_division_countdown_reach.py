import numpy as np
from scripts import systems_division_countdown_reach as m


def test_extreme_forecasts_bound_every_row_specific_mixture():
    rng = np.random.default_rng(42)
    a = rng.uniform(size=80)
    x,y = rng.uniform(size=(2,80,11))
    truth = rng.integers(2,size=80).astype(float)
    menus,width = m.menus(a,x,y,truth,9)
    mix = rng.dirichlet(np.ones(23),size=80)
    pred = (np.c_[a,x,y]*mix).sum(1)
    assert np.all((pred-truth)**2>=menus['all'])
    assert np.all(menus['pair']>=menus['calibrated'])
    assert np.all(menus['calibrated']>=menus['all'])
    np.testing.assert_allclose(menus['signs'],np.maximum(0.,abs(truth-a)-width)**2,atol=1.e-14)


def test_necessary_reach_is_strict_and_monotone():
    assert m.bracket(lambda k:k>1.)[0]==1.
    lo,hi = m.bracket(lambda k:k>7.23)
    assert lo<=7.23<hi and hi-lo<3.e-7
    assert m.bracket(lambda k:k>2048.) is None


def test_recording_balance_and_partition():
    unit = np.array([0,0,0,1])
    y = np.array([0.,1.,0.,1.])
    state = np.array([0,2,1,3])
    a = np.array([.5,.4,.7,.3])
    q = np.array([.5,.6,.8,.9])
    summarize = m.aggregate(unit)
    np.testing.assert_allclose(summarize(y),[1./3,1.])
    by_state = m.components(a,q,y,state,summarize)
    expected = summarize((y-a)**2)-summarize((y-q)**2)
    np.testing.assert_allclose(by_state.sum(1),expected,atol=1.e-15)
    np.testing.assert_allclose(by_state[:,4:],0.)
