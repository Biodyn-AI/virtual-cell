"""Synthetic tests for a sustained transition, a recent artifact and fair workload."""
import itertools
import numpy as np
import pytest
from scipy.integrate import quad
from scripts import systems_division_transitions as m
from scripts import systems_division_transitions_score as scorer
from scripts import systems_division_transitions_verify as audit


def test_integration_of_positive_shifts():
    for score,norm in [(-9.,4.),(0.,2.),(7.,6.)]:
        expected = quad(lambda x: np.sqrt(2/np.pi)*np.exp(score*x-.5*(norm+1)*x*x),
                        0.,np.inf)[0]
        np.testing.assert_allclose(m.ratio(score,norm),expected,rtol=1.e-9)


def test_steps_point_toward_now_and_require_continuous_history():
    seq = np.zeros((2,17,4))
    seq[:,1,:] = [-1.,2.,3.,4.]
    mask = np.ones((2,17),bool)
    change = m.steps(seq,mask)
    np.testing.assert_allclose(change[0,:2],[[1,-2,np.log(21)],[-1,2,np.log(21)]])
    for j in (3,12):
        mask[0,j] = False
        with pytest.raises(ValueError):
            m.steps(seq,mask)
        mask[0,j] = True


def test_motion_invariant_to_common_translation_and_rotation():
    seq = np.random.default_rng(328).normal(size=(9,17,4))
    mask = np.ones((9,17),bool)
    original = m.steps(seq,mask)
    seq[:,:,2:] = seq[:,:,2:]@np.array([[0.,-1.],[1.,0.]])+[38.,43.]
    np.testing.assert_allclose(m.steps(seq,mask),original,atol=2.e-13,rtol=0.)


def test_shift_distinguishes_persistent_shrinkage_and_one_frame_flip():
    delta = np.zeros((2,16,3))
    valid = np.ones((2,16),bool)
    delta[:,:2] = [-3,-3,3]
    delta[1,1,:2] = 3
    source = np.stack([np.zeros(3),np.ones(3)])
    posterior = m.states(delta,valid,source,'state')
    assert posterior[0].argmax()==3 and posterior[1].argmax()==5
    assert (posterior.sum(1)<=1.).all() and (posterior>=0).all()
    assert m.states(delta,valid,source,'no_flip')[:,5].max()==0


def test_same_newest_motion_different_prior_and_mask_padding():
    delta = np.zeros((2,16,3))
    delta[:,0,2] = 2.
    delta[1,3:,2] = 4.
    mask = np.ones((2,16),bool)
    source = np.stack([np.zeros(3),np.ones(3)])
    a = m.states(delta,mask,source,'state')
    assert a[0,2]>a[1,2]
    pooled = m.states(delta,mask,source,'pooled')
    np.testing.assert_array_equal(pooled[0],pooled[1])
    mask[:,3:] = False
    padded = m.states(delta,mask,source,'state')
    np.testing.assert_array_equal(padded[0],padded[1])


@pytest.mark.parametrize('mode',['pooled','short','latest','no_flip','raw','state'])
def test_vectorization_matches_independent_templates(mode):
    rng = np.random.default_rng(949)
    delta = rng.normal(size=(81,16,3))
    mask = np.arange(16)[None,:]<rng.integers(4,17,size=(81,1))
    source = np.array([[-.1,.2,.1],[1.2,.7,1.]])
    expected = audit.slow(delta,mask,source,mode)
    np.testing.assert_allclose(m.states(delta,mask,source,mode),expected,atol=2.e-12,rtol=0.)


def test_fits_never_see_query_and_images_remain_separate():
    rng = np.random.default_rng(624)
    n = 120
    lag = rng.integers(-1,4,n)
    f = np.tile([0,1,2,3],60)
    h = np.repeat(np.arange(24,72,2),10)
    raw = rng.uniform(.002,.6,(len(h),2))
    base = rng.uniform(.002,.4,len(h)-n)
    delta = rng.normal(size=(len(h),16,3))
    valid = np.ones((len(h),16),bool)
    source = np.stack([np.zeros(3),np.ones(3)])
    estimates,weights,meta = m.forecast(delta,valid,source,raw,lag,f,h,base)
    assert estimates.shape==(n,len(m.NAMES))
    assert np.isfinite(estimates).all() and (estimates>=0.).all() and (estimates<=1.).all()
    audit.model(delta,valid,source,raw,lag,f,h,base,estimates,weights,meta)
    delta[-1] += 5.
    raw[-1] = .99
    later,_,other = m.forecast(delta,valid,source,raw,lag,f,h,base)
    for mode in meta:
        for j in (0,1):
            np.testing.assert_array_equal(other[mode][j]['coef'],meta[mode][j]['coef'])
    np.testing.assert_array_equal(later[:-10],estimates[:-10])


def test_common_budget_is_per_image_with_fractional_ties():
    score = np.array([[.9,.05,.12],[.9,.1,.08],[.9,.12,.08],
                      [.7,.05,.12],[.1,.01,.15],[.8,.03,.09]])
    hits = np.array([1,0,1,0,0,1],bool)
    idx = np.array([0,0,0,1,1,1])
    hours = np.full(6,48)
    record = scorer.matched(idx,hours,hits,score)
    assert record['pilot']['alerts']==2
    assert record['prior']['alerts']==3
    assert record['fixed']['alerts']==2
    np.testing.assert_allclose(record['pilot']['found'],[4/3,1,1.5])
    # Pilot scores select the split in each image at the prior's budgets (1, 2).
    np.testing.assert_allclose(record['prior']['found'],[5/3,2,1])
    audit.matched(idx,hours,hits,score,record)


def test_zero_alert_images_and_all_ties():
    idx = np.array([0,0,1,1,1])
    hits = np.array([True,False,True,True,False])
    hours = np.full(5,52)
    scores = np.full((len(hours),3),.03)
    record = scorer.matched(idx,hours,hits,scores)
    assert record['pilot']['alerts']==record['prior']['alerts']==0
    assert record['fixed']['alerts']==2
    np.testing.assert_allclose(record['fixed']['found'],np.full(3,.5+2/3))
    audit.matched(idx,hours,hits,scores,record)


def test_rivals_and_exact_omission_reselection():
    names = [f'f{i}' for i in range(238)]
    names[:8] = sorted(scorer.old.OTHER)
    names[208],names[215],names[221],names[229],names[237] = 'renewal','pose_pulse','event_survival','cal_time','incidence'
    names[167], names[177] = 'unrestricted_age','truncated_age'
    earlier = m.parent
    names += list(earlier.parent.parent.parent.NAMES)+list(earlier.parent.parent.NAMES)
    names += list(earlier.parent.NAMES)+list(earlier.NAMES)+list(m.NAMES[:-1])
    labels,groups = scorer.roster(names)
    assert len(labels)==41616 and len(groups['history944'])==38227
    assert len(groups['local'])==25200
    assert all(m.NAMES[-1] not in name for name in labels)
    rng = np.random.default_rng(949)
    errors = rng.random((3,len(labels)))
    own, chance = rng.random((2,3))
    _, result, dropped = scorer.compare(names,errors,own,chance)
    expected = []
    for row in itertools.product(range(3),repeat=3):
        choice = list(row)
        expected.append(errors[choice].mean(0).min()-own[choice].mean())
    np.testing.assert_allclose(np.quantile(expected,[.025,.975]),result['comparisons']['full']['absolute']['95'])
    for j in range(3):
        keep = np.arange(3)!=j
        np.testing.assert_allclose(dropped[j,len(names)],errors[keep].mean(0).min()-own[keep].mean())
