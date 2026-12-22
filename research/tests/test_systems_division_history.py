"""Synthetic tests for the timed risk sets and the historical assessment."""
import itertools

import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import expit

from scripts import systems_division_history as m
from scripts import systems_division_history_score as score
from scripts import systems_division_history_verify as verify


def fixture(seed=8):
    rng = np.random.default_rng(seed)
    n = 48
    hour = np.repeat([24, 26, 36, 46, 48, 50], 12)
    field = np.tile(np.repeat([1, 2], 6), 6)
    x = rng.random((len(hour), 30))
    x[:, 0] = hour
    h = rng.dirichlet(np.ones(6), len(hour))
    p = rng.uniform(.002, .8, len(hour))
    y = rng.integers(0, 6, n)
    y[:6] = [2, 2, 1, 0, 3, 5]
    return dict(x=x, field=field, hour=hour, heads=h, bank=rng.random((len(hour),10)),
                calibration=y, p=p, key=np.arange(len(hour)))


def test_offset_compounds_exactly():
    q = fixture()
    for mode in ('history_hazard','hist_binary'):
        z = m.prepare(q, mode)
        np.testing.assert_allclose(1-np.prod(1-expit(z.offset), axis=1), q['p'], atol=1e-13)
        assert np.all(z.event.sum(1) == (q['calibration']>=2))
        if mode!='hist_binary':
            assert z.risk[:6].sum(1).tolist() == [1,1,4,4,2,4]
            assert z.event[4].tolist() == [False,True,False,False]
    censored = m.prepare(q, 'hist_resolved')
    assert not censored.risk[2].any()


def test_holdout_and_image_boundary():
    q = fixture()
    trial = m.prepare(q,'history_hazard')
    n = len(q['calibration'])
    beta = np.random.default_rng(16).normal(0,.1,trial.width)
    fit = trial.loss(beta)
    before = trial.predict(beta)
    q['x'][-1, 17] += 500.
    q['p'][-1] /= 20.
    after = m.prepare(q,'history_hazard')
    np.testing.assert_equal(after.loss(beta)[0], fit[0])
    np.testing.assert_equal(after.loss(beta)[1], fit[1])
    np.testing.assert_equal(before[:-1], after.predict(beta)[:-1])
    q['hour'][n-1] = 48
    with pytest.raises(ValueError):
        m.prepare(q,'history_hazard')


@pytest.mark.parametrize('mode', ['history_hazard','hist_race','hist_marginal','hist_binary','hist_resolved','hist_no_loss'])
def test_tied_efron_against_explicit_denominators(mode):
    p = fixture()
    model = m.prepare(p,mode)
    beta = np.linspace(-.11,.12,model.width)
    value,grad = model.loss(beta)
    direct,other = verify.objective(p, mode, beta)
    np.testing.assert_allclose(value, direct, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(grad, other, atol=1.e-10, rtol=0.)
    discrepancy = check_grad(lambda x:model.loss(x)[0], lambda x:model.loss(x)[1], beta)
    assert discrepancy < .0001


@pytest.mark.parametrize('mode',['hist_shared','history_hazard','hist_local'])
def test_fit_replay(mode):
    samples = [fixture(2),fixture(12)]
    tables = [m.prepare(p,mode) for p in samples]
    weights, info = m.fit(tables, mode)
    assert info['gradient'] < .008 and weights.shape == (2,tables[0].width)
    verify.check_fit(samples,mode,weights)
    changed = weights.copy()
    changed[0,0] += .2
    with pytest.raises((AssertionError, ValueError)):
        verify.check_fit(samples,mode,changed)


def test_reassignment_with_ties_keeps_image_multiset():
    correction = np.array([.3,.5,.1,.4,.6,.2])
    rank = np.array([1.,0.,1.,0.,.5,.5])
    actual = m.assign(correction,rank,np.array([1,2,1,2,1,1]),np.array([2,4,2,4,6,6]))
    np.testing.assert_equal(actual,[.1,.4,.3,.5,.2,.6])


def test_roster_and_every_omission():
    names = [f'f{i}' for i in range(238)]
    names[:8] = sorted(score.old.OTHER)
    names[208],names[215],names[221],names[229],names[237] = 'renewal','pose_pulse','event_survival','cal_time','incidence'
    names[167], names[177] = 'unrestricted_age','truncated_age'
    names += list(m.NAMES[:-1])
    labels, groups = score.roster(names)
    assert len(labels) == 30628 and len(groups['history907']) == 28204
    assert len(groups['local']) == 24310
    assert all(m.NAMES[-1] not in name for name in labels)
    rng = np.random.default_rng(923)
    errors = rng.random((3,len(labels)))
    own, chance = rng.random((2,3))
    _, result, dropped = score.compare(names,errors,own,chance)
    expected = []
    for row in itertools.product(range(3),repeat=3):
        choice = list(row)
        expected.append(errors[choice].mean(0).min()-own[choice].mean())
    full = result['comparisons']['full']
    np.testing.assert_allclose(np.quantile(expected,[.025,.975]),full['absolute']['95'])
    for j in range(3):
        select = np.arange(3)!=j
        np.testing.assert_allclose(dropped[j,len(names)],errors[select].mean(0).min()-own[select].mean())


def test_strictly_local_coefficients_ignore_other_laboratory():
    a,b,c = [m.prepare(fixture(i),'hist_local') for i in [31,76,15]]
    first = m.fit([a,b],'hist_local')[0][0]
    second = m.fit([a,c],'hist_local')[0][0]
    np.testing.assert_array_equal(first,second)
