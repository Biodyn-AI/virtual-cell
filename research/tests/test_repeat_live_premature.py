"""Literal small examples for delayed division costs and recording resampling."""
from itertools import product

import numpy as np
import pytest

from scripts import repeat_live_premature as timing


def toy():
    # Fields 0..5 include a delayed event, second-window interruption,
    # continuing negative, unlinked survivor and a boundary event.
    h = np.array([24,26,24,26,24,26,24,32,34,34])
    field = np.array([0,0,1,1,2,2,3,4,4,5])
    lag = np.array([0,1,0,-1,0,0,0,0,2,0])
    prev = np.array([-1,0,-1,2,-1,4,-1,-1,7,-1])
    return h, field, lag, prev


def test_disjoint_groups_and_boundary():
    groups, first, second = timing.classify(*toy())
    assert [timing.GROUPS[i] for i in groups] == [
        'premature','immediate','later_interruption','interruption','continuing',
        'unlinked','unlinked','premature','immediate','final_negative']
    np.testing.assert_array_equal(first, [0,7])
    np.testing.assert_array_equal(second, [1,8])


@pytest.mark.parametrize('bad', ['field','time','gap','duplicate','future','overflow','branch'])
def test_link_guards(bad):
    h, f, lag, prev = toy()
    if bad == 'field':
        f[1] = 4
    if bad == 'time':
        h[1] = 28
    if bad == 'gap':
        lag[0] = -1
    if bad == 'duplicate':
        f[3], prev[3] = 0, 0
    if bad == 'future':
        h[-1] = 36
    if bad == 'overflow':
        prev[-1] = 11
    if bad == 'branch':
        lag[0] = 1
    with pytest.raises(ValueError):
        timing.classify(h, f, lag, prev)


def test_literal_best_exchange_or_sum_preserving_move():
    # Test every feasible split of mass on the 0.1 grid, including boundaries.
    for i, j in product(range(11), repeat=2):
        p, q = i/10, j/10
        guesses = np.array([p,q])
        event = np.array([False,True])
        variations = timing.changes(guesses, event, np.array([0]), np.array([1]), np.ones(2,bool))
        loss = {key:np.square(value-event).sum() for key,value in variations.items()}
        assert loss['erase'] == pytest.approx((1-q)**2)
        assert loss['events'] == pytest.approx(p*p)
        assert loss['exchange'] == pytest.approx(min(p*p+(1-q)**2,q*q+(1-p)**2))
        options = [a*a/100 + (10-b)**2/100 for a,b in product(range(11), repeat=2) if a+b==i+j]
        assert loss['move'] == pytest.approx(min(options))
        assert loss['base']-loss['move'] == pytest.approx(2*p*(1-q))
        assert variations['move'].sum() == pytest.approx(p+q)
        np.testing.assert_array_equal(guesses,[p,q])


def test_truncated_pair_only_erases_the_origin():
    p = np.array([.8,.4])
    variants = timing.changes(p, np.array([False,True]), np.array([0]), np.array([1]), np.array([True,False]))
    for method in ('move','exchange'):
        np.testing.assert_array_equal(variants[method],p)
    assert variants['erase'][0] == 0


def test_profile_bank_and_equal_recording_weights():
    z = np.array([[.2,.5,.1,.3],[.4,.4,.7,.9],[.1,.1,.2,.6]])
    names, probabilities = timing.bank(z)
    assert len(set(names)) == len(names) == 21
    np.testing.assert_allclose(probabilities[:,5],[1/3,.8,.4])
    np.testing.assert_allclose(probabilities[:,6],z[:,:2].mean(1))
    by_field = timing.average(np.array([[0.,2.],[0.,4.],[1.,1.]]), np.array([4,4,8]))
    np.testing.assert_allclose(by_field, [[0,3],[1,1]])


def test_paired_trials_match_all_draws_and_reselected_omissions():
    losses = np.array([[.12,.8,.21],[.82,.09,.28],[.2,.4,.35]])
    weights, mass = timing.samples(3)
    report, leave = timing.summarize(losses,weights,mass)
    gaps = []
    for draw in product(range(3),repeat=3):
        m = losses[list(draw)].mean(0)
        gaps.append(min(m[:2])-m[-1])
    assert report['draws']==len(gaps)
    for name,q in [('95',.025),('975',.0125),('99375',.003125)]:
        expected = np.quantile(gaps,[q,1-q],method='inverted_cdf')
        np.testing.assert_allclose([report['low'+name],report['high'+name]],expected)
    for i,(index,gap) in enumerate(leave):
        actual = np.delete(losses,i,0).mean(0)
        assert index==actual[:2].argmin()
        assert gap==pytest.approx(min(actual[:2])-actual[-1])


def test_screen_requires_positive_omissions_and_both_labs():
    rows = {(site,endpoint,'move','field'):dict(gain=.1,gain_pct=.25,low975=.002,min_gain=.001)
            for site in ('Clemson20','Granada') for endpoint in timing.ENDPOINTS}
    assert timing.proceed(rows,'move')
    rows['Granada','all','move','field']['min_gain']=0
    assert not timing.proceed(rows,'move')
    rows['Granada','all','move','field']['min_gain']=.001
    rows['Clemson20','strict','move','field']['gain']=0
    assert not timing.proceed(rows,'move')
