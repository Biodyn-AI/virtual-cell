import numpy as np
import pytest

from scripts import repeat_five_cross_marker as model
from scripts.repeat_five_gating import valid, WIDTH
from scripts.repeat_surface_score import GRID


def sample():
    rng = np.random.default_rng(328)
    curves = np.sort(rng.random((3,128,6,64)), axis=-1)
    return curves[:,:96], curves[:,96:], rng.integers(0,37,(3,96,6))


def test_feature_order_and_training_scale():
    inner, outer, _ = sample()
    p = inner[0,0]
    features = model.features(inner)
    expected = np.stack([(1-p)@WIDTH,(p*(1-p))@WIDTH,(p*(1-p)*(1-2*p))@WIDTH], axis=-1)
    np.testing.assert_allclose(features[0,0], expected)
    x,q,scale = model.design(inner,outer)
    centered = features.reshape(3,3,32,6,3)
    centered = centered-centered.mean(2,keepdims=True)
    truth = np.sqrt((centered**2).mean((0,1,2))).clip(min=.001)
    np.testing.assert_allclose(truth,scale)
    np.testing.assert_allclose(x,(centered/truth).reshape(-1,18))
    np.testing.assert_allclose(q.reshape(3,32,18).mean(1),0.,atol=2.e-12)
    np.testing.assert_array_equal(scale,model.design(inner,.5*outer)[2])


def test_against_augmented_least_squares():
    inner,outer,y = sample()
    x,q,_ = model.design(inner,outer)
    err = (y[...,None]<=GRID[:-1])-inner
    err = err.reshape(3,3,32,6,64)
    rhs = (err-err.mean(2,keepdims=True)).reshape(len(x),-1)
    target = np.vstack((rhs,np.zeros((18,rhs.shape[1]))))
    augmented = np.vstack((x,np.sqrt(2*len(x))*np.eye(18)))
    w = np.linalg.lstsq(augmented,target,rcond=None)[0]
    out,weights,scale,gap = model.forecasts(inner,outer,y)
    assert gap<1.e-9 and out.shape==(3,8,32,6,64) and valid(out)
    np.testing.assert_allclose(weights[-1].reshape(18,-1),w,atol=1.e-12)
    np.testing.assert_array_equal(weights[6],.5*weights[-1])
    for j in range(6):
        own = np.arange(18)//3==j
        assert not weights[0,~own,j].any() and not weights[1,own,j].any()
    assert not weights[2,np.arange(18)%3!=0].any()


def test_predictions_of_another_marker_can_correct_the_target():
    rng = np.random.default_rng(155)
    p = np.full((2,128,6,64),.5)
    high = rng.random((2,128))>.5
    p[:,:,1] = np.where(high,.95,.05)[...,None]
    y = np.where(high[:,:96,None],0,1)*np.ones((2,96,6))
    got,w,_,_ = model.forecasts(p[:,:96],p[:,96:],y)
    truth = high[:,96:]
    losses = ((got[:,:,:,0,0]-truth[:,None])**2).mean((0,2))
    assert losses[7]<losses[0] and losses[7]<losses[3]
    assert np.abs(w[-1,3:6,0]).max()>0


def test_constant_forecasts_and_no_between_person_correction():
    p = np.full((2,128,6,64),.25)
    p[1]=.75
    y = np.arange(2)[:,None,None]*np.ones((2,96,6))
    got,w,s,_ = model.forecasts(p[:,:96],p[:,96:],y)
    np.testing.assert_allclose(got,np.broadcast_to(p[:,None,96:],got.shape),atol=1.e-11)
    assert np.max(abs(w))<1.e-10 and np.all(s==.001)


def test_query_permutations_preserve_controls_and_fit():
    x,q,y = sample()
    a,w,s,_ = model.forecasts(x,q,y)
    b,v,t,_ = model.forecasts(x,q[:,::-1],y)
    np.testing.assert_allclose(b,a[:,:,::-1],atol=1.e-12)
    np.testing.assert_array_equal(v,w)
    np.testing.assert_array_equal(t,s)


def test_incomplete_block_nonmonotone_curve_or_missing_count():
    x,q,y = sample()
    with pytest.raises(ValueError):
        model.forecasts(x[:,1:],q,y[:,1:])
    with pytest.raises(ValueError):
        model.forecasts(x,q[...,::-1],y)
    with pytest.raises(ValueError):
        model.forecasts(x,q,np.full(y.shape,np.nan))
