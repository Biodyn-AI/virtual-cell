import itertools
import numpy as np
from scripts import systems_division_alerts as m


def test_ties_multiple_images_and_empty_events():
    idx = np.repeat([0,0,1],[2,21,3])
    hours = np.repeat([48,50,48],[2,21,3])
    scores = np.ones((26,3))*.4
    scores[0,1:] = [.6,.2]
    scores[1,1:] = [.2,.6]
    y = np.zeros(26,bool)
    y[[0,24,25]] = True
    alerts,chance,found = m.tally(idx,hours,y,scores)
    np.testing.assert_equal(alerts,[3,1])
    np.testing.assert_allclose(chance,[.5,2/3])
    np.testing.assert_allclose(found[0],[.5,1,1,0])
    np.testing.assert_allclose(found[1],np.repeat(2/3,4))


def test_counting_matches_literal_sort_and_is_order_invariant():
    rng = np.random.default_rng(982)
    idx = rng.integers(0,3,804)
    hours = rng.integers(0,4,len(idx))
    scores = rng.integers(0,9,(len(idx),11))/8.
    y = rng.random(len(idx))<.25
    pairs = [(scores[:,i]+scores[:,j])/2 for i,j in itertools.combinations(range(10),2)]
    bank = np.c_[scores[:,:-1],np.array(pairs).T,scores[:,-1]]
    want = m.literal(idx,hours,y,bank)
    for order in [np.arange(len(idx)),rng.permutation(len(idx))]:
        for got,ref in zip(m.tally(idx[order],hours[order],y[order],scores[order]),want):
            np.testing.assert_allclose(got,ref,atol=1e-12)


def test_draws_reselect_the_strongest_detector_even_if_a_different_one_wins_overall():
    hits = np.array([[2.,0,1],[0.,1,1]])
    stats = m.compare(['a','b'],{'full':slice(None)},['a','b','trust_cell'],
                      hits,np.array([100,100]),np.array([.5,.5]))
    assert stats['full']['winner']=='a'
    assert stats['full']['gain']==0.
    np.testing.assert_equal(stats['full']['omissions'],[0.,-10.])
    np.testing.assert_allclose(stats['full']['bounds']['95'],[-9.25,0.])
    assert stats['assignment']['gain']==5.
