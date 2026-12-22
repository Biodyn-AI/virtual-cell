import numpy as np
import pytest
from scipy.stats import nbinom, poisson

from scripts.repeat_five_compound import (
    METHODS, bin_probability, midrank, update, predict_direct, fits,
)


def test_integrated_counts_match_explicit_mixture_and_include_tail():
    shape = np.array([4., 7., 4.])
    rate = np.array([6., 18.])
    states = np.array([[.3,.7],[.55,.45],[.8,.2]])
    target = np.array([3., 12.])
    edges = np.array([0,2,7,30])
    for fixed in (True,False):
        rows = bin_probability(shape,rate,states,target,edges,fixed)
        for i,a in enumerate(shape):
            expected = np.zeros(len(edges)+1)
            for w,b,r in zip(states[i],rate,target,strict=True):
                cdf = poisson.cdf(edges,r) if fixed else nbinom.cdf(edges,a,b/(b+r))
                expected += w*np.diff(np.r_[0.,cdf,1.])
            np.testing.assert_allclose(rows[i],expected,atol=1.e-13)


def test_expected_rank_matches_enumeration_with_self_and_ties():
    p = np.array([[.9,.05,.05],[0.,.2,.8],[.1,.7,.2]])
    for q in (p,np.eye(3)[[1,2,2,0]]):
        expected = [sum(x[i]*y[j]*((i>j)+.5*(i==j)) for y in q for i in range(3)
                        for j in range(3))/len(q) for x in p]
        np.testing.assert_allclose(midrank(p,q.mean(0)),expected)
    np.testing.assert_allclose(midrank(p).mean(),.5)
    np.testing.assert_allclose(midrank(p[:1]),.5)


def test_one_component_update_does_not_use_missing_outcomes_as_zero():
    x = np.full((2,5),2.)
    y = np.full((1,6),3.)
    rates = np.ones((1,11))
    mix = np.ones((1,1))
    for fixed in (False,True):
        revised,weights = update(x,y,np.array([0,0]),rates,mix,fixed)
        empty = np.exp(-5.) if fixed else (4/9)**4
        dropped = 2*empty/(1-empty)
        seen = 1. if fixed else 32/15
        query = 1. if fixed else 14/9
        hidden = 1. if fixed else 4/9
        np.testing.assert_allclose(revised[:,:5],4.01/(.01+seen+query+dropped*hidden))
        np.testing.assert_allclose(revised[:,5:],3.01/(.01+seen))
        np.testing.assert_allclose(weights,1.)


def test_repeated_inputs_and_unobserved_marker_are_well_defined():
    x = np.ones((136,5))
    y = np.zeros((1,128,6))
    values,info = predict_direct([x],y,steps=2)
    assert tuple(values)==METHODS[:7]
    assert len(info)==5
    for arms in values.values():
        np.testing.assert_allclose(arms[0],.5)
    with pytest.raises(ValueError):
        predict_direct([x],y[:,:127],steps=1)


def test_direct_predictions_are_equivariant_to_query_order():
    rng = np.random.default_rng(42)
    panels = [rng.poisson(1.5,size=(n,5))+1 for n in (141,153)]
    labels = rng.poisson(3.,size=(2,128,6))
    regular,info = predict_direct(panels,labels,steps=3)
    reverse = [np.vstack((x[:128],x[128:][::-1])) for x in panels]
    alternate,_ = predict_direct(reverse,labels,steps=3)
    for k in regular:
        for a,b in zip(regular[k],alternate[k],strict=True):
            np.testing.assert_allclose(a,b[::-1],atol=2.e-12)
            np.testing.assert_allclose(a.mean(0),.5,atol=1.e-13)
    assert np.max(abs(regular[METHODS[0]][0]-regular[METHODS[4]][0]))>1.e-5


def test_each_calibration_uses_one_direction_and_excludes_held_site():
    g = np.eye(102)
    g[:-1,-1] = g[-1,:-1] = .01
    weights = fits({'a':g,'b':g*np.nan},exclude='b')
    assert tuple(weights)==METHODS[7:]
    for v,j in zip(weights.values(),[95,96,97,98,99,100,94],strict=True):
        np.testing.assert_array_equal(np.flatnonzero(v),np.r_[:94,j])
        np.testing.assert_allclose(v[j],.01/1.00001)
    with pytest.raises(ValueError):
        fits({'a':g},exclude='b')
