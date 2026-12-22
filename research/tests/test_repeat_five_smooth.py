from itertools import product

import numpy as np
import pytest

from scripts.repeat_five_pooling import PRIOR, fit, peer_weights
from scripts.repeat_five_smooth import (METHODS, transition, basis, solve, smooth, split,
                                        reference_block)


def sample(n=128):
    rng = np.random.default_rng(625)
    x = rng.normal(size=(4, 10))
    y = rng.integers(30, size=(4, n, 6))
    y[0, :, 3] = 0
    y[1, 0, 5] = 8000
    w = rng.uniform(.25, 2., y.shape[:2])
    return y, w/w.mean(1,keepdims=True), x


def test_overlaps_via_finite_population():
    # The exact joint counts below include two ties spanning boundaries.
    mass = np.array([3,5,6,2])
    ranks = np.repeat(np.arange(4),mass)
    for count in (1,4,8):
        computed = transition(mass/16, count)
        direct = np.zeros((4,4))
        for group in np.split(ranks,count):
            for i,j in product(group,repeat=2):
                direct[i,j] += 1/(mass[i]*len(group))
        np.testing.assert_allclose(computed,direct,atol=1e-14)
        np.testing.assert_allclose(mass@computed,mass)
    with pytest.raises(ValueError):
        transition(np.array([.2,0.,.8]),4)


def test_all_resolutions_preserve_equal_inputs_and_tail():
    own = np.stack((PRIOR,PRIOR**2))
    predictions, gap = basis(own,PRIOR)
    assert gap<1e-11 and predictions.shape==(2,5,64)
    np.testing.assert_allclose(predictions[0],np.tile(PRIOR,(5,1)),atol=1e-13)
    np.testing.assert_allclose(predictions[:,-1],own)
    np.testing.assert_allclose(predictions[1,0],PRIOR,atol=1e-13)
    assert np.diff(predictions,axis=-1).min()>=-1e-12
    assert np.all(predictions[:,:,-1]<1.)


def test_solution_duplicate_inputs_and_optimum_at_boundary():
    for gram, expected in [(np.ones((5,5)),np.full(5,.2)),
                           (np.outer(np.arange(1.,6.),np.arange(1.,6.)),np.eye(5)[0])]:
        coef, gap = solve(gram)
        np.testing.assert_allclose(coef,expected,atol=1e-9)
        assert gap < 1e-9


def test_personal_and_peer_anchors_match_earlier_fit():
    y,w,x = sample()
    full, stats = smooth(y,w,x)
    assert full.shape==(4,11,6,64)
    own,peer,a,_,_ = fit(y,w,peer_weights(x))
    np.testing.assert_allclose(full[:,0],own,atol=1e-12)
    np.testing.assert_allclose(full[:,1],peer,atol=1e-12)
    np.testing.assert_allclose(full[:,2],own*(1.-a[:,None])+peer*a[:,None],atol=1e-10)
    assert len(METHODS)==8 and METHODS[-1]=='smooth_joint'
    assert stats['gap']<1e-9
    assert full.min()>=-1e-12 and full.max()<=1+1e-12 and np.diff(full,axis=-1).min()>=-1e-12


def test_fourfold_omission_including_peer_labels():
    y,w,x = sample()
    order = split(len(y))
    assert order.shape==(4,4,32)
    for people in order.transpose(1,0,2):
        np.testing.assert_array_equal(np.sort(people.flatten()), np.arange(128))
    old = reference_block(y,w,x,order[0])
    y[np.arange(len(y))[:,None],order[0]] = 555
    new = reference_block(y,w,x,order[0])
    np.testing.assert_array_equal(old,new)
    with pytest.raises(ValueError):
        reference_block(y,w,x,np.zeros((4,32),int))


def test_unshifted_predictions_permute_with_participants():
    y,w,x = sample(96)
    p = [3,0,2,1]
    direct,_ = smooth(y,w,x)
    other,_ = smooth(y[p],w[p],x[p])
    include = [i for i in range(11) if i!=3+METHODS.index('smooth_rotated')]
    np.testing.assert_allclose(other[:,include],direct[p][:,include],rtol=0.,atol=1e-9)
