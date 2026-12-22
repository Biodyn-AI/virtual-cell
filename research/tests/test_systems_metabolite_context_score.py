"""Synthetic tests of endpoint order, biomass correction and comparator eligibility."""
import numpy as np
import pytest

from scripts import systems_metabolite_context_score as score


def test_run_aggregation_precedes_loss_and_persistence_is_within_run():
    values = np.array([[1.,2.,3.,1.,1.,10.,1.,1.,1.],
                       [2.,4.,6.,2.,2.,2.,8.,8.,8.]])
    observed = score.observe(values)
    np.testing.assert_allclose(observed,[[1.,-1.],[-1.,1.],[0.,0.]])
    y = observed[:,:,None]
    loss = score.losses(np.zeros_like(y),y)
    np.testing.assert_equal(loss[:,0,0],[1.,1.,0.,1.])
    carry = score.persist(y)
    assert np.isnan(carry[:,0]).all()
    np.testing.assert_equal(carry[:,1], y[:,0])
    with pytest.raises(ValueError):
        score.observe(values[:,:-1])
    with pytest.raises(ValueError):
        score.observe(values*0.)


def test_integral_time_offsets_and_transport():
    y = score.analytic(18.,"matched")
    delayed = score.analytic(18.,"staggered")
    denominator = score.analytic(18.,"shared")
    expected = 18. + np.expm1(.017*24)/.017
    assert 2**y[0,-1] == pytest.approx(expected/42)
    assert 2**delayed[0,-1] == pytest.approx((24+expected)/66)
    assert 2**denominator[0,-1] == pytest.approx(expected/66)
    np.testing.assert_equal(y[1],delayed[1])
    np.testing.assert_equal(y[1],denominator[1])
    np.testing.assert_equal(y[:,:-1],0.)
    assert 0. < score.analytic(18.,"matched",transport=True)[1,-1] < y[1,-1]


def test_pairs_no_candidate_or_partial_and_ties():
    forged = {"finite":np.array([3.,1.]),"a":np.array([2.,2.]),"b":np.array([2.,0.])}
    out = score.with_pairs(forged)
    assert set(out)=={"finite","a","b","a+b"}
    np.testing.assert_equal(out["a+b"],[2.,1.])
    best, names = score.best({"first":2., "second":2.+1e-13, "other":3.})
    assert best==2. and set(names)=={"first","second"}


def test_groups_and_failure_do_not_dilute_scores():
    by_molecule = np.full((2,9),np.nan)
    by_molecule[:,[5,6,7]] = 0.25
    assert score.metric(by_molecule,"pgam_three","both")==.25
    assert score.metric(by_molecule,"all","both") is None
    by_molecule[:] = 0.
    by_molecule[1,8] = .9
    assert score.metric(by_molecule,"no_lactate","both")==0.
    assert score.metric(by_molecule,"no_pep","both")==pytest.approx(.9/16)
    assert score.metric(by_molecule,"Lactate","48")==.9
    assert score.metric(by_molecule,"no_lactate_pep","24")==0.


def test_shared_denominator_uses_late_vehicle_and_not_the_delayed_prediction():
    x = np.arange(1.,10.)
    rows = dict(vehicle=np.stack((x,2*x)),treated=np.stack((1.5*x,3*x)),
                staggered=np.stack((x,4*x)))
    expected = {"matched":1.5,"staggered":2.,"shared":.75}
    for clock,value in expected.items():
        y = score.relative(rows,clock)
        np.testing.assert_allclose(np.exp2(y[0]),value)
        np.testing.assert_allclose(np.exp2(y[1]),1.5)


def test_feedback_uses_only_registered_doses_without_empty_off_dose():
    cases = [{"dose_nM":3.12},{"dose_nM":0.,"metabolic_states":[[4,2],[8,3]]},
             {"dose_nM":1.56,"metabolic_states":[[4,4],[32,3]]}]
    np.testing.assert_equal(score.feedback(cases,[1,0]),[[1.,0.],[0.,2.]])
    with pytest.raises(ValueError):
        score.feedback(cases[:2],[1,0])
    with pytest.raises(ValueError):
        score.feedback(cases+cases[-1:],[1,0])
