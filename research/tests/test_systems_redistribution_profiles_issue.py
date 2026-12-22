"""Audit inner scaling, estimates and the extra fixed average without a laboratory."""
import numpy as np
import pytest
from scripts import systems_redistribution_profiles as issue


def example():
    groups = np.arange(60)%4
    rng = np.random.default_rng(42)
    raw = rng.exponential(size=(60,2,2,2))
    cache = {}
    for hold in issue.regional.HOLDS:
        ids = np.flatnonzero(np.isin(groups,hold))
        cache[hold] = dict(indices=ids,experts=rng.normal(size=(len(ids),2,9)))
    return groups,raw,cache


def test_outer_outcomes_cannot_influence_combination():
    groups,raw,cache = example()
    estimate,w = issue.combine(raw,groups,0,.1,cache)
    raw[groups==0] = np.nan
    altered,weights = issue.combine(raw,groups,0,.1,cache)
    np.testing.assert_equal(estimate,altered)
    np.testing.assert_equal(w,weights)
    assert min(w)>=0 and abs(sum(w)-1)<1.e-7 and len(w)==9
    np.testing.assert_allclose(estimate,cache[0,]['experts']@w)


def test_refuse_wrong_parent_order():
    groups,raw,cache = example()
    cache[0,1]['indices'] = cache[0,1]['indices'][::-1]
    with pytest.raises((ValueError,AssertionError)):
        issue.combine(raw,groups,0,.1,cache)


def test_order_and_fixed_average():
    assert len(set(issue.METHODS))==len(issue.METHODS)==185
    assert issue.METHODS[-12:]==issue.EXTRA
    assert issue.METHODS[173]==issue.NOMINEE
    assert issue.EXTRA[1:-1]==issue.model.INDIVIDUAL
    z = np.array([[10.,6.]])
    previous = dict(regional_core=z,regional_mixed=2*z)
    np.testing.assert_equal(issue.average(previous,3*z),2.25*z)
