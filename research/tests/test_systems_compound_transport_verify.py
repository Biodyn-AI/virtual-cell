"""1002. Exercise an independent replay against artificial donors and profiles only."""
import numpy as np
import pytest
from scripts import systems_compound_transport as proposal
from scripts import systems_compound_transport_verify as check
from scripts import systems_citrate_joint_test as legacy


def example():
    rng = np.random.default_rng(42)
    donors = np.array([4,3,7,3,2,1,1])
    curves = [rng.dirichlet(np.ones(c),size=12) for c in (3,4,5,6)]
    curves[0][0] = [1.,0.,0.]
    curves[2][8] = [1.,0.,0.,0.,0.]
    return donors,curves


def test_cumulative_distance_and_projection():
    z = np.eye(4)
    signed = np.subtract.outer(np.arange(4),np.arange(4))
    a,b = check.distances([z])
    np.testing.assert_allclose(a,abs(signed)/3.)
    np.testing.assert_allclose(b[1:,1:],abs(signed[1:,1:])/2.04)
    np.testing.assert_allclose(check.simplex([[1.,2.,-5.],[.6,.5,-.1],[0.,0.,0.]]),
                               [[0.,1.,0.],[.55,.45,0.],[1./3]*3],atol=1.e-13)


def test_all_modes_hold_every_tumor_and_keep_each_permitted_reference_once():
    d,inputs = example()
    for j in range(len(inputs)):
        p,valid = check.reconstruct(d,inputs,j)
        q,mask = proposal.predict(d,inputs,j)
        np.testing.assert_allclose(p,q,atol=1.e-11,rtol=0.)
        np.testing.assert_array_equal(valid,mask)
        changed = [x.copy() for x in inputs]
        changed[j][np.where(d==3)[0]] = np.eye(changed[j].shape[1])[0]
        np.testing.assert_allclose(check.reconstruct(d,changed,j)[0][d==3],p[d==3],atol=1.e-12)


def test_donors_first_and_no_empty_masks():
    donors = np.array([1,1,2])
    losses = np.arange(12.).reshape(3,2,2)
    mask = np.array([[True,False],[True,True],[False,True]])
    np.testing.assert_allclose(check.aggregate(donors,losses,mask),[[2.5,3.5],[10.,11.]])
    mask[0] = False
    with pytest.raises(ValueError):
        check.aggregate(donors,losses,mask)


def test_resampling_support_and_intervals():
    n = 8
    w,freq = check.resampling(n)
    old,counts = legacy.sampling.schedule(n)
    np.testing.assert_array_equal(w,old)
    np.testing.assert_array_equal(freq,counts)
    np.testing.assert_array_equal(w[:n+1],old[:n+1])
    gain = np.linspace(-.75,.25,len(freq))**2
    for frequency in [None,freq]:
        for relative in [None,gain+.01]:
            a = legacy.intervals(gain,frequency,relative)
            b = check.bounds(gain,frequency,relative)
            assert set(a)==set(b)
            for key in a:
                np.testing.assert_allclose(a[key],b[key],atol=1.e-10)
    assert all(x is None for x in check.bounds(gain,freq,gain*0.).values())


def test_individual_and_resampled_winners_and_tamper_detection():
    rng = np.random.default_rng(1234)
    n = 8
    w,freq = check.resampling(n)
    scores = w@rng.random((n,4))
    for label,idx in [('field',[0,1,2]),('other',[2])]:
        winner = ['a','b','other'][np.argmin(scores[0,:3])] if len(idx)>1 else label
        records,omitted = legacy.contrast('Michigan','TV',label,scores[:,-1],scores[:,idx].min(1),n,freq,winner,len(idx))
        gap,_ = check.contrast('Michigan',label,idx,['a','b','other'],n,scores,freq,records,omitted)
        assert gap<1.e-8
        omitted[2]['gain05'] += .001
        with pytest.raises(AssertionError):
            check.contrast('Michigan',label,idx,['a','b','other'],n,scores,freq,records,omitted)
