import itertools
import numpy as np
import pytest
from scripts import systems_division_recalibration as m
from scripts import systems_division_recalibration_score as scorer
from scripts import systems_division_recalibration_verify as verify


def fixture(seed=0):
    rng = np.random.default_rng(seed)
    hour = np.repeat(np.arange(2,54,2),18)
    field = np.tile(np.repeat([0,5],[10,8]),len(hour)//18)
    x = rng.random((len(hour),30))
    x[:,0] = hour
    lag = rng.choice([-1,0,1],p=[.12,.7,.18],size=int((hour<48).sum()))
    return x,field,lag


def test_training_cutoffs_and_delayed_labels():
    x,f,lag = fixture()
    raw,states = m.trees(x,f,lag,rounds=4)
    other = lag.copy()
    other[x[:len(lag),0]>=24] = 0
    early,unused = m.trees(x,f,other,rounds=4)
    rows = (x[:,0]>=24)&(x[:,0]<36)
    np.testing.assert_equal(raw[:rows.sum()],early[:rows.sum()])
    assert np.max(abs(raw-early))>0.
    assert verify.tree_check(x,f,lag,states,raw)<1.e-12
    with pytest.raises(ValueError):
        m.trees(x,f,lag[:-1],rounds=2)


def test_weights_same_total_per_recording_and_evidence():
    p = np.array([.1,.05,.4,.7,.09])
    f = np.array([1,1,1,2,2])
    y = np.array([1.,0.,0.,0.,0.])
    w = m.observe.weights(f)
    np.testing.assert_allclose(w,[5/6]*3+[5/4]*2)
    ratio = (.25*(.90/.60))**(5/6)*((1-.7/4)/.30)**(5/4)
    want = .01+.98*ratio**2/(64+ratio**2)
    assert m.evidence(p,y,w)[0]==pytest.approx(want)
    assert m.evidence(p,np.ones(len(p)),w)[0]<want


def test_ties_pooling_and_invariance():
    a = np.array([.96,.21,.21,.37])
    levels = np.array([.7,.3,.2,.1])
    assigned = m.assign(a,levels)
    np.testing.assert_allclose(assigned,[.7,.15,.15,.3])
    np.testing.assert_equal(m.assign(np.array([.4]),np.array([.7])),[.7])
    left = np.array([.2,.15,.12,.1,.09,.08,.07,.07,.07,.04])
    right = np.ones(10)*.9
    # Deliberately create a crossing near the boundary of the top tenth.
    y = m.profile(left,right,[1.,0.])
    assert np.all(np.diff(y)<=0) and y[0]==y[1]
    perm = np.array([1,3,2,0])
    np.testing.assert_allclose(m.assign(a[perm],levels),assigned[perm])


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


def test_nonnegative_profile_fit_exact_ties_constant_learner():
    p = np.ones(20)*.4
    q = np.tile([.1,.7],10)
    wt = np.ones(20)
    groups = [np.arange(20)]
    y = np.arange(20)%2
    params = m.coefficients(p,q,groups,wt,y,.5,False)
    assert min(params)>=0 and max(params)<=1
    assert m.profile(np.array([.5]),np.array([.3]),params).shape==(1,)


def test_roster_and_every_omission():
    names = [f'f{i}' for i in range(238)]
    names[:8] = sorted(scorer.old.OTHER)
    names[208],names[215],names[221],names[229],names[237] = 'renewal','pose_pulse','event_survival','cal_time','incidence'
    names[167], names[177] = 'unrestricted_age','truncated_age'
    names += list(m.parent.parent.NAMES)+list(m.parent.NAMES)+list(m.NAMES[:-1])
    labels,groups = scorer.roster(names)
    assert len(labels)==35778 and len(groups['history932'])==32897
    assert len(groups['local'])==24753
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
