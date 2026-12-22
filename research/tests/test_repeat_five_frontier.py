import numpy as np
import pytest

from scripts.repeat_five_frontier import bounds, alternatives, independent_loss, check_nested


def test_known_conflicting_pair_and_tangent_bound():
    # The first cohort wants only the first forecast. The second wants only the other.
    grams = np.array([[[[1.,1.],[1.,2.]]],[[[2.,1.],[1.,1.]]]])
    low,high,weights,dual,values = bounds(grams,np.ones(2))
    assert low<=-25.+1.e-9 and high>=-25.-1.e-9 and high-low<1.e-5
    np.testing.assert_allclose(weights,[[.5,.5]],atol=1.e-7)
    np.testing.assert_allclose(dual,[.5,.5],atol=1.e-7)
    np.testing.assert_allclose(values,[1.25,1.25],atol=1.e-7)


def test_separate_protein_weights_recover_opposing_rules_and_duplicate_inputs():
    grams = np.array([[[[1.,1.],[1.,2.]],[[2.,1.],[1.,1.]]]])
    low,high,w,_,_ = bounds(grams,np.array([1.25]))
    assert low>=20.-1.e-8 and high<=20.+1.e-8
    np.testing.assert_allclose(w,np.eye(2),atol=1.e-8)
    d = np.ones((1,2,3,3))
    low,high,*_ = bounds(d,np.ones(1))
    assert abs(low)+abs(high)<1.e-6
    with pytest.raises(ValueError):
        bounds(-d,np.ones(1))


def test_unrelated_pair_formula_matches_direct_average():
    rng = np.random.default_rng(42)
    residual = rng.normal(size=(6,4,50))
    w = rng.dirichlet(np.ones(4),size=6)
    single = (residual**2).mean(2)
    a,b = np.triu_indices(4,1)
    quarters = ((.25*residual[:,a]+.75*residual[:,b])**2).mean(2)
    estimate = independent_loss(single,quarters,w)
    truth = (np.einsum('mi,mij->mj',w,residual)**2).mean()
    assert abs(estimate-truth)<1.e-13


def test_coverage_and_missing_nested_gain():
    panels = list(alternatives(6,True))
    assert len(panels)==28 and len(set(panels))==28
    assert len(list(alternatives(6,False)))==22
    check_nested((1.,1.1),(1.2,1.3))
    with pytest.raises(ValueError):
        check_nested((1.2,1.3),(1.,1.1))
