import itertools
import numpy as np
import pytest
from scripts import systems_division_pilot as m
from scripts import systems_division_pilot_score as scorer
from scripts import systems_division_pilot_verify as verify


def test_gate_and_profile_have_separate_evidence():
    assert m.policy(.2,.8)['support']==(0.,.8)
    assert m.policy(.5,.2)['support']==(0.,.5)
    assert m.policy(.7,.3)['support']==(.7,.7)
    assert m.policy(.8,.9)['free']==(.8,.9)
    assert m.policy(.1,.8)['reversed']==(.8,.1)


def test_field_cutoff_and_exact_grid():
    h = np.repeat(np.arange(2,72,2),2)
    lag = np.zeros((h<=46).sum())
    m.boundary(h,lag)
    with pytest.raises(ValueError):
        m.boundary(h,lag[1:])
    h[0] = 100
    with pytest.raises(ValueError):
        m.boundary(h,lag)


def test_weights_same_total_per_recording_and_evidence():
    p = np.array([.1,.05,.4,.7,.09])
    f = np.array([1,1,1,2,2])
    y = np.array([1.,0.,0.,0.,0.])
    w = m.observe.weights(f)
    np.testing.assert_allclose(w,[5/6]*3+[5/4]*2)
    ratio = (.25*(.90/.60))**(5/6)*((1-.7/4)/.30)**(5/4)
    want = .01+.98*ratio**2/(64+ratio**2)
    assert m.parent.evidence(p,y,w)[0]==pytest.approx(want)
    assert m.parent.evidence(p,np.ones(len(p)),w)[0]<want


def test_ties_pooling_and_invariance():
    a = np.array([.96,.21,.21,.37])
    levels = np.array([.7,.3,.2,.1])
    assigned = m.parent.assign(a,levels)
    np.testing.assert_allclose(assigned,[.7,.15,.15,.3])
    np.testing.assert_equal(m.parent.assign(np.array([.4]),np.array([.7])),[.7])
    left = np.array([.2,.15,.12,.1,.09,.08,.07,.07,.07,.04])
    right = np.ones(10)*.9
    # Deliberately create a crossing near the boundary of the top tenth.
    y = m.parent.profile(left,right,[1.,0.])
    assert np.all(np.diff(y)<=0) and y[0]==y[1]
    perm = np.array([1,3,2,0])
    np.testing.assert_allclose(m.parent.assign(a[perm],levels),assigned[perm])


@pytest.mark.parametrize('seed',[1,6,9,38])
def test_fit_compare_independent_order_statistics_and_holdout(seed):
    rng = np.random.default_rng(seed)
    h = np.repeat(np.arange(24,56,2),35)
    f = np.tile(np.repeat([5,2],[13,22]),16)
    n = np.count_nonzero(h<48)
    p = rng.random(len(h))
    p[10:20] = .4
    y = rng.integers(0,2,n)
    raw = rng.random((len(h),2))
    base = rng.random((len(h)-n,5))
    scores,fit = m.forecast(p,raw,f,h,y,base)
    assert 0<=scores.min() and scores.max()<=1
    assert scores.shape==(len(base),len(m.NAMES))
    out = verify.check(p,raw,f,h,y,base,scores,fit)
    assert out['forecasts']<1.e-11
    p[-1] += .01
    raw[-1] = 0.
    base[-1] = .9
    after,info = m.forecast(p,raw,f,h,y,base)
    assert info==fit
    np.testing.assert_equal(after[h[n:]<54],scores[h[n:]<54])


def test_roster_and_every_omission():
    names = [f'f{i}' for i in range(238)]
    names[:8] = sorted(scorer.old.OTHER)
    names[208],names[215],names[221],names[229],names[237] = 'renewal','pose_pulse','event_survival','cal_time','incidence'
    names[167], names[177] = 'unrestricted_age','truncated_age'
    names += list(m.parent.parent.parent.NAMES)+list(m.parent.parent.NAMES)+list(m.parent.NAMES)+list(m.NAMES[:-1])
    labels,groups = scorer.roster(names)
    assert len(labels)==38226 and len(groups['history938'])==35779
    assert len(groups['local'])==24976
    assert all(m.NAMES[-1] not in name for name in labels)
    rng = np.random.default_rng(938)
    errors = rng.random((3,len(labels)))
    own, chance = rng.random((2,3))
    _, result, dropped = scorer.compare(names,errors,own,chance)
    expected = []
    for row in itertools.product(range(3),repeat=3):
        choice = list(row)
        expected.append(errors[choice].mean(0).min()-own[choice].mean())
    full = result['comparisons']['full']
    np.testing.assert_allclose(np.quantile(expected,[.025,.975]),full['absolute']['95'])
    for j in range(3):
        keep = np.arange(3)!=j
        np.testing.assert_allclose(dropped[j,len(names)],errors[keep].mean(0).min()-own[keep].mean())
