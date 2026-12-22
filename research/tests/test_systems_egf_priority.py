import numpy as np
import pytest
import torch

from vhcell import systems_egf_priority as model


def test_nested_probability_targets_and_fractional_ties_within_each_group():
    y = np.r_[np.arange(-50,50),np.ones(80)*.2,np.repeat([.5,-.5],10)]
    folds = np.repeat([2,3],100)
    bins = model.targets(y/100.,folds)
    assert bins.shape==(200,9) and bins.min()>=0.
    np.testing.assert_allclose(bins.sum(1),1.)
    for sub in np.split(bins,2):
        np.testing.assert_allclose(sub[:,:8].reshape(100,4,2).sum((0,2)),[2,3,5,10])
    np.testing.assert_allclose(bins[180:,:4].sum(1),.25)
    np.testing.assert_equal(bins[190:,1::2],0.)
    np.testing.assert_equal(bins[180:190,0:8:2],0.)
    other = model.targets(np.r_[y[:100],np.zeros(100)]/100.,folds)
    np.testing.assert_equal(bins[:100],other[:100])
    np.testing.assert_equal(other[100:,-1],1.)


def test_decision_is_most_likely_signed_event():
    p = np.array([[.25,.04,.71],[.30,.4,.3],[.08,.08,.84]])
    np.testing.assert_allclose(model.signed(p),[-.25,.4,.08])
    with pytest.raises(ValueError):
        model.signed(2*p)


def test_prioritization_uses_only_visible_training_truth_and_excludes_sources():
    rng = np.random.default_rng(59)
    torch.set_num_threads(1)
    train = np.arange(330)<300
    folds = np.repeat([1,2,3],100)
    p = rng.normal(0,.01,(330,21,3))
    bio = rng.normal(size=(330,8))
    y = rng.normal(0,.01,300)
    def fitted(truth):
        return model.predict(p,bio,train,folds,truth,0,seeds=(3,),epochs=1)
    first = fitted(y)
    assert first.shape==(7,30) and np.isfinite(first).all() and (abs(first)<=1).all()
    bio[:] = 0.
    second = fitted(y)
    np.testing.assert_equal(first[-2:],second[-2:])
    p[:,9:] *= -1.
    np.testing.assert_equal(second[-1],fitted(y)[-1])
    with pytest.raises(ValueError):
        fitted(np.r_[y,np.ones(30)])
