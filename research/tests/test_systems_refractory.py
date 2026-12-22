import numpy as np
import pytest
from vhcell import systems_refractory as r


def test_shape_norm_shape_exchange_and_rest():
    a = np.array([[[0.,0.,0.],[1.,2.,3.],[-3.,-4.,-1.]]])
    b = np.array([[[0.,0.,0.],[2.,4.,6.],[-1.,-2.,-3.]]])
    for key in ('rms','peak'):
        c = r.exchange(a,b,key)
        np.testing.assert_array_equal(c[:,0],0.)
        np.testing.assert_allclose(c[:,1],b[:,1])
        np.testing.assert_allclose(r.amplitude(c,key),r.amplitude(b,key))
        np.testing.assert_allclose(c[:,2]/c[:,2,:1],a[:,2]/a[:,2,:1])
        np.testing.assert_allclose(r.exchange(c,a,key),a)
        a[0,0,0] = 1.
        with pytest.raises(ValueError):
            r.exchange(a,b,key)
        a[0,0,0] = 0.
    a[:,1] = 0
    with pytest.raises(ValueError):
        r.exchange(a,b,'peak')


def test_factorial_decomposition_all_draws():
    a,b,c,d = np.random.default_rng(42).uniform(.1,2.,(4,80))
    parts = r.components(a,b,c,d)
    np.testing.assert_allclose(parts['shape']+parts['amplitude'],d-a)
    np.testing.assert_allclose(parts['shape_minus_amplitude'],b-c)
    np.testing.assert_allclose(r.components(a,a,d,d)['shape'],0.)
    np.testing.assert_allclose(r.components(a,d,a,d)['amplitude'],0.)


def test_paired_statistics_have_equal_program_weight_and_deletions():
    totals = np.array([[[3.,4.],[2.,4.]],[[4.,2.],[3.,5.]]])
    counts = np.array([[2,1],[1,1]])
    x = r.paired(totals,counts,500,611)
    assert x.shape==(503,2)
    np.testing.assert_allclose(x[0],.5*(totals[0].sum(0)/3+totals[1].sum(0)/2))
    np.testing.assert_allclose(x[1],.5*(totals[0,1]+totals[1,1]))
    np.testing.assert_array_equal(x,r.paired(totals,counts,500,611))
