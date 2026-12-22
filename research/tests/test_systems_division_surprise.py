"""Synthetic tests for the visible-prefix model and matching before the historical run."""
import itertools
import numpy as np
import pytest
from scripts import systems_division_surprise as m
from scripts import systems_division_surprise_score as scorer
from scripts import systems_division_surprise_verify as audit


def test_history_sealed_against_current_step_and_image_scale():
    rng = np.random.default_rng(954)
    seq = rng.normal(size=(90,5,4))
    x,y = m.step(seq)
    expected,target = audit.features(seq)
    np.testing.assert_allclose(x,expected,atol=2.e-13)
    np.testing.assert_allclose(y,target,atol=2.e-13)
    seq[:,:,2:] = 17*(seq[:,:,2:]@np.array([[0,1],[-1,0]]))+313
    np.testing.assert_allclose(m.step(seq)[0],x,atol=2.e-12)
    np.testing.assert_allclose(m.step(seq)[1],y,atol=2.e-12)
    seq[:,0] = rng.normal(size=(len(seq),4))
    seq[:,:,2:] -= seq[:,0:1,2:]
    after,changed = m.step(seq)
    np.testing.assert_allclose(after,x,atol=2.e-12)
    assert np.max(abs(changed-y))>1.e-2


def test_stationary_and_turned_and_zero_denomination():
    seq = np.zeros((3,5,4))
    seq[1,0,3] = 4.
    seq[2,:,2] = [8.,5.,4.,5.,4.]
    x,y = m.step(seq)
    np.testing.assert_equal(x[:2],0.)
    np.testing.assert_allclose(x[2,-2:],[-1,-1])
    np.testing.assert_allclose(y[:,2],[0.,4.,np.log(4)])
    with pytest.raises(ValueError):
        m.step(seq[:,:4])


def panel():
    rng = np.random.default_rng(922)
    h = np.repeat(np.r_[np.arange(2,46.5,.5),np.arange(48,72,2)],18)
    f = np.tile(np.repeat(np.arange(6),3),len(h)//18)
    raw = rng.normal(size=(len(f),5,4))
    x,y = m.step(raw)
    return x,y,f,h,rng


def test_recording_and_time_exclusion_for_every_feature():
    x,y,f,h,_ = panel()
    rows = (h>=24)&(h%2==0)
    fitted,meta = m.pretrain(x,y,f,h)
    use = (f[rows]%3==0)&(h[rows]<36)
    assert meta['24_0']['n']==int(sum((h<24)&(f%3!=0)))
    # Alter every target and precursor in the held fold or future except issue rows being scored.
    disturbed = ((h>=24)|(f%3==0))&~(rows&(h<36)&(f%3==0))
    y[disturbed] = 123.
    x[disturbed] = 16.
    after,changed = m.pretrain(x,y,f,h)
    np.testing.assert_array_equal(changed['24_0']['coef'],meta['24_0']['coef'])
    for k in fitted:
        np.testing.assert_allclose(after[k][use],fitted[k][use],rtol=0.,atol=2.e-12)


def test_constant_motion_without_any_shape_variation():
    x,y,f,h,_ = panel()
    features,meta = m.pretrain(x*0.,y*0.,f,h)
    for arr in features.values():
        np.testing.assert_equal(arr,0.)
    np.testing.assert_allclose(meta['24_0']['var'],1.e-6,rtol=0.,atol=0.)


def test_independent_replay_rejects_modified_motion_coefficients():
    x,y,f,h,_ = panel()
    _,meta = m.pretrain(x,y,f,h)
    meta['48_1']['coef'][2][0] += .01
    with pytest.raises(AssertionError):
        audit.replay(x,y,f,h,meta)


def test_all_auxiliary_fits_and_outcomes_replayed_independently():
    x,y,f,h,rng = panel()
    features,meta = m.pretrain(x,y,f,h)
    reconstructed,worst = audit.replay(x,y,f,h,meta)
    assert worst<1.e-9
    for mode in features:
        np.testing.assert_allclose(reconstructed[mode],features[mode],rtol=0.,atol=1.e-9)
    rows = (h>=24)&(h%2==0)
    size = int(sum(rows&(h<=46)))
    raw = rng.uniform(.002,.6,(sum(rows),2))
    lag = rng.integers(-1,4,size)
    base = rng.uniform(.002,.7,sum(rows)-size)
    estimates,notes = m.forecast(features,raw,lag,f[rows],h[rows],base)
    assert np.isfinite(estimates).all() and (estimates>=0.).all() and (estimates<=1.).all()
    audit.model(reconstructed,raw,lag,f[rows],h[rows],base,estimates,notes)
    for matrix in features.values():
        matrix[-1] += 7.
    after,_ = m.forecast(features,raw,lag,f[rows],h[rows],base)
    np.testing.assert_array_equal(estimates[:-18],after[:-18])


def test_common_budget_is_per_image_with_fractional_ties():
    score = np.array([[.9,.05,.12],[.9,.1,.08],[.9,.12,.08],
                      [.7,.05,.12],[.1,.01,.15],[.8,.03,.09]])
    hits = np.array([1,0,1,0,0,1],bool)
    idx = np.array([0,0,0,1,1,1])
    hours = np.full(6,48)
    record = scorer.matched(idx,hours,hits,score)
    np.testing.assert_allclose(record['pilot']['found'],[4/3,1,1.5])
    np.testing.assert_allclose(record['prior']['found'],[5/3,2,1])
    audit.matched(idx,hours,hits,score,record)


def test_full_contest_keeps_prior_groups_and_all_omissions():
    names = [f'f{i}' for i in range(238)]
    names[:8] = sorted(scorer.old.OTHER)
    names[208],names[215],names[221],names[229],names[237] = 'renewal','pose_pulse','event_survival','cal_time','incidence'
    names[167], names[177] = 'unrestricted_age','truncated_age'
    earlier = m.parent.parent
    names += list(earlier.parent.parent.parent.NAMES)+list(earlier.parent.parent.NAMES)
    names += list(earlier.parent.NAMES)+list(earlier.NAMES)+list(m.parent.NAMES)+list(m.NAMES[:-1])
    labels,groups = scorer.roster(names)
    assert len(labels)==44850 and len(groups['history949'])==41617
    assert len(groups['local'])==25425
    assert all(m.NAMES[-1] not in name for name in labels)
    rng = np.random.default_rng(954)
    errors = rng.random((3,len(labels)))
    own, chance = rng.random(3),rng.random(3)
    _, result, dropped = scorer.compare(names,errors,own,chance)
    expected = []
    for row in itertools.product(range(3),repeat=3):
        choice = list(row)
        expected.append(errors[choice].mean(0).min()-own[choice].mean())
    np.testing.assert_allclose(np.quantile(expected,[.025,.975]),result['comparisons']['full']['absolute']['95'])
    for j in range(3):
        keep = np.arange(3)!=j
        np.testing.assert_allclose(dropped[j,len(names)],errors[keep].mean(0).min()-own[keep].mean())
