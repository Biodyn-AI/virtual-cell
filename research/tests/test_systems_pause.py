import numpy as np
from scipy.linalg import expm
from scipy.stats import gamma

from vhcell.systems_pause import transit, pause_step, travel_minutes


def test_exact_transit_against_augmented_matrix_exponential_and_step():
    rng = np.random.default_rng(16)
    time = np.array([.01,.5,20.,400.])
    signal = np.array([1.2,.8,1.1,2.1])
    start = rng.uniform(.5,2.,(4,4))
    actual = transit(start,signal,time,2.)
    for i,delay in enumerate(time):
        matrix = -np.eye(5)+np.eye(5,k=-1)
        matrix[0,0] = 0.
        expected = expm(matrix*8/delay)@np.r_[signal[i],start[i]]
        np.testing.assert_allclose(actual[i],expected[1:],atol=2.e-12)
    out = transit(np.ones((4,4)),signal,time,2.)
    np.testing.assert_allclose(out[:,-1],1+(signal-1)*gamma.cdf(2.,4,scale=time/4))


def test_pause_rest_and_step_balance():
    ones = np.ones(3)
    np.testing.assert_equal(pause_step(ones,ones,ones,17),ones)
    init = np.array([.2,.8,1.2])
    rate = np.array([2.,1.,.3])
    final = pause_step(ones,init,rate,1.e5)
    np.testing.assert_allclose(.5*(1+rate)*final,init)
    half = pause_step(ones,init,rate,5.)
    np.testing.assert_allclose(pause_step(half,init,rate,5.),pause_step(ones,init,rate,10.))


def test_travel_uses_qualified_lengths_and_reproducible_controls():
    span = np.array([2000,4000,8000,-1])
    valid = span>0
    values = travel_minutes(span,valid,'coupled')
    np.testing.assert_equal(values,[1.,2.,4.,2.])
    for mode,factor in [('fast',.5),('slow',2.)]:
        np.testing.assert_equal(travel_minutes(span,valid,mode),values*factor)
    np.testing.assert_equal(travel_minutes(span,valid,'median'),np.full(4,2.))
    np.testing.assert_equal(np.sort(travel_minutes(span,valid,'shuffle')),np.sort(values))
