import numpy as np
from scripts import early1050_issue as pulse
from scripts import early1050_verify as review


def test_independent_kinetics_check():
    t = np.array([0.,2.,11.,32.,60.,270.,2880.])
    erk = np.array([0.,.22,.81,.65,.56,.58,.2])
    peak = np.array([48.,130.,77.])
    size = np.array([4.2,2.,11.])
    flag = np.array([1.,0.,1.])
    rates = np.array([550.,1234.,20.])
    base = np.random.default_rng(42).normal(size=(2,len(t),3))*.1
    expected = pulse.forecasts(t,erk,(peak,size,flag),rates,base)
    actual = review.replay(t,erk,peak,size,flag,rates,base)
    np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-8)


def test_weighted_minima_reselected():
    rng = np.random.default_rng(1050)
    x = rng.uniform(.02,.2,(2,6,30))
    counts = rng.integers(10,55,(2,6))
    w = review.old.draws(counts,101,637)
    groups = {'prior_direct':np.arange(12,21),'same_prior':np.arange(1,12),'wider':np.arange(1,30)}
    actual = review.minima(x,counts,w,groups)
    for name,ids in groups.items():
        np.testing.assert_allclose(actual[name],(w@x.reshape(-1,30)[:,ids]).min(1))
