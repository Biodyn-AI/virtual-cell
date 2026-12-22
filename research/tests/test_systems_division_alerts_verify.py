"""Independent checks for study 982. Only synthetic decisions and recordings."""
from itertools import permutations, product
import json

import numpy as np
import pytest

from scripts import systems_division_alerts_verify as v


def test_tied_cutoff_matches_all_random_tie_orders():
    # 21 cells, two slots, with one clear winner and three tied runners-up.
    y = np.array([True, True, False, True]+[False]*17)
    scores = np.array([[.9,.7,.7,.7]+[.1]*17,[.7,.9,.7,.7]+[.1]*17,
                       [.9,.7,.9,.9]+[.1]*17,[.4]*21])
    expected = []
    for s in scores[:3]:
        counts = []
        for ordering in permutations(range(4)):
            first = sorted(ordering,key=lambda i:-s[i])[:2]
            counts.append(y[first].sum())
        expected.append(np.mean(counts))
    np.testing.assert_allclose(v.hits(scores,y,2),expected+[2*3/21])
    np.testing.assert_equal(v.hits(scores[:,2:3],y[2:3],1),0.)
    with pytest.raises(AssertionError):
        v.hits(np.array([[np.nan]]),np.ones(1,bool),1)


def test_image_budget_includes_interruptions_and_event_free_images():
    f = np.array([7,3,7,3,3,3])
    t = np.array([48,48,48,48,50,48])
    lag = np.array([1,-1,0,1,0,0])
    p = np.array([[1.,0.],[1.,0.],[0.,1.],[0.,.5],[1.,1.],[0.,.5]])
    replay = v.count_images(f,t,lag,p,np.ones(6),[(0,1)])
    for key,expected in dict(units=[3,7],counts=[4,2],events=[1,1],alerts=[2,1]).items():
        np.testing.assert_array_equal(replay[key],expected)
    np.testing.assert_allclose(replay['chance'],[1/3,1/2])
    # Two singles, one equal pair, then the all-tied nominee.
    np.testing.assert_allclose(replay['found'],[[0,.5,0,1/3],[1,0,.5,.5]])


def test_reselection_matches_literal_ordered_resampling_and_deletion():
    # The last column is the nominee. It may never become a competitor.
    found = np.array([[2,0,1,3],[0,2,1,3],[1,1,2,3.]])
    n = np.array([50,100,150])
    chance = np.array([.5,.75,.9])
    groups = {'full':np.array([0,1,2]),'public':np.array([0,2])}
    points,removed,draws,mass = v.reselect(found,n,chance,groups,2)
    def slow(ids):
        mean = (1000*found[ids]/n[ids,None]).mean(0)
        return mean[-1]-np.r_[mean[:2],max(mean[:-1]),max(mean[0],mean[2]),
                              np.mean(1000*chance[ids]/n[ids])]
    np.testing.assert_allclose(points,slow([0,1,2]))
    np.testing.assert_allclose(removed,[slow([1,2]),slow([0,2]),slow([0,1])])
    full = np.array([slow(list(ids)) for ids in product(range(3),repeat=3)])
    assert sum(mass)==27
    for j in range(full.shape[1]):
        limits = v.limits(draws[:,j],mass)
        for tag,tail in [('95',.025),('975',.0125),('99375',.003125)]:
            np.testing.assert_allclose(limits[tag],np.quantile(full[:,j],[tail,1-tail]))


def test_pair_sample_covers_both_ends_and_every_group_leader():
    groups = {'full':np.arange(10),'public':np.array([1,2]),'local':np.array([0,4,5])}
    rates = np.array([1,2,3,0,2,4,1,5,0,0])
    sample = v.pair_sample(rates,groups,4,2)
    assert set(sample)=={4,5,7,9}
    assert json.loads(json.dumps(sample))==sample


def test_report_validation_rejects_an_omission_change_and_wrong_winner():
    # A and B have equal rates despite different raw detections.
    saved = dict(counts=np.array([50,100]),events=np.array([1,2]),alerts=np.array([2,4]),
                 found=np.array([[1.,0.,1.],[0.,2.,1.]]),chance=np.array([.04,.08]))
    contrasts = {}
    alternatives = {'a':[20,0],'b':[0,20],'assignment':[.8,.8]}
    for key in ('a','b','full','assignment'):
        winner = 'b' if key=='full' else key
        def delta(rows):
            nominee = np.mean(np.array([20.,10.])[rows])
            allowed = ('a','b') if key=='full' else [key]
            return nominee-max(np.mean(np.array(alternatives[k])[rows]) for k in allowed)
        samples = [delta(list(draw)) for draw in product(range(2),repeat=2)]
        bounds = {k:np.quantile(samples,[q,1-q]).tolist()
                  for k,q in [('95',.025),('975',.0125),('99375',.003125)]}
        contrasts[key] = dict(winner=winner,rate=np.mean(alternatives[winner]),
            detected={'a':1,'b':2,'assignment':.12}[winner],gain=delta([0,1]),
            omissions=[delta([1]),delta([0])],bounds=bounds)
    info = dict(decisions=150,events=3,alerts=6,detected=2,rate=15,comparisons=contrasts)
    inputs = (info,saved,['a','b'],['a','b','trust_cell'],{'full':np.arange(2)})
    assert v.compare(*inputs)['omissions']==8
    contrasts['full']['omissions'][0] += 1
    with pytest.raises(AssertionError):
        v.compare(*inputs)
    contrasts['full']['omissions'][0] -= 1
    contrasts['full']['winner'] = 'trust_cell'
    with pytest.raises(AssertionError):
        v.compare(*inputs)


def test_match_prior_workload_checks_all_three_ordered_totals():
    prior = dict(comparisons={'history978':{'winner':'a+b'}},
                 matched={'fixed':{'alerts':9,'found':[6.,5.,4.]}})
    labels = ['a','memory_joint','a+b','trust_cell']
    replay = dict(alerts=np.array([5,4]),found=np.array([[0,2,2,3],[0,3,2,3]]))
    v.check_prior(prior,labels,replay)
    prior['matched']['fixed']['found'][1:] = [4.,5.]
    with pytest.raises(AssertionError):
        v.check_prior(prior,labels,replay)
