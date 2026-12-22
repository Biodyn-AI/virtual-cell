import numpy as np
import pytest
import torch

from scripts.repeat_five_covariance import joint
from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared, predict
from scripts.repeat_five_signal import (signal_fit, predict_signal, signal_correlation,
                                        combine, METHODS)
from scripts.repeat_percentile_projection import project


def test_direct_augmented_reference_system():
    rng = np.random.default_rng(42)
    n,m,t,k = 3,6,12,4
    a,b = rng.normal(size=(2,n,m,t,k))
    y = rng.normal(size=(n,t,m))
    design = np.zeros((n,t,m,n+1,m,k))
    for person in range(n):
        for j in range(m):
            design[person,:,j,0,j] = a[person,j]
            design[person,:,j,1+person,j] = b[person,j]
    u = rng.normal(size=(m,m))
    c = u@u.T+.2*np.eye(m)
    g,w,h = signal_fit(a,b,y,c)
    np.testing.assert_allclose(h@h,c,atol=2.e-13,rtol=0.)
    np.testing.assert_allclose(h,h.T,atol=1.e-14)
    assert np.linalg.eigvalsh(h).min()>0
    matrix = (h@design.reshape(n,t,m,-1)).reshape(n*t*m,-1)
    width = matrix.shape[1]
    direct = np.linalg.lstsq(np.vstack([matrix,np.eye(width)]),
                             np.r_[y.ravel(),np.zeros(width)],rcond=None)[0]
    np.testing.assert_allclose(np.concatenate([g[None],w]).ravel(),direct,atol=6.e-13,rtol=0.)
    identity = signal_fit(a,b,y,np.eye(m))
    for part,expected in zip(identity[:2],joint(a,b,y,np.eye(m)),strict=True):
        np.testing.assert_allclose(part,expected,atol=1.e-13)
    with pytest.raises(ValueError):
        signal_fit(a,b,y,-c)


def test_equal_people_and_seeded_column_shuffle():
    x = np.arange(60.).reshape(10,6)
    y = np.tile(x,(8,1))
    y[:,2] *= -1
    x[:,1] = y[:,1] = .3
    r = signal_correlation([x,y])
    np.testing.assert_allclose(r[1],np.eye(6)[1],atol=1.e-14)
    assert abs(r[0,2])<1.e-14 and r[0,3]==pytest.approx(1.)
    rng = np.random.default_rng(39401)
    shuffled = [np.column_stack([rng.permutation(col) for col in p.T]) for p in (x,y)]
    expected = signal_correlation(shuffled)
    np.testing.assert_allclose(signal_correlation([x,y],39401),expected,atol=1.e-14)
    assert abs(expected[0,2])>.01
    with pytest.raises(ValueError):
        signal_correlation([x[:,:5]])


def test_query_reordering_and_independent_fit():
    torch.manual_seed(394)
    models = [Shared(RankNet()).double().eval() for _ in range(2)]
    p = [torch.randint(0,6,(128+i,5)).double() for i in [31,21,32]]
    y = torch.randint(0,5,(3,128,6)).double()
    r = signal_correlation([np.random.default_rng(394).normal(size=(30,6))])
    forecasts,metrics = predict_signal(models,p,y,r,39401)
    flip = [torch.cat((z[:128],z[128:].flip(0))) for z in p]
    reverse,_ = predict_signal(models,flip,y,r,39401)
    assert np.shape(metrics['correlation'])==(6,6)
    with torch.inference_mode():
        baseline = [predict(model,p,y) for model in models]
    for i,(left,right) in enumerate(zip(*baseline,strict=True)):
        np.testing.assert_allclose(forecasts[0][i],((left+right)/2).numpy(),atol=2.e-12,rtol=0.)
        # A fixed random permutation depends on the order of its input.
        for j in (0,1,2,3,5):
            np.testing.assert_allclose(forecasts[j][i],reverse[j][i][::-1],atol=2.e-12,rtol=0.)


def test_nominee_and_all_control_changes():
    rng = np.random.default_rng(52)
    parent = project(rng.normal(size=(64,6)))
    raw = rng.random((2,6,64,6))
    v = combine(parent,raw)
    assert list(v)==list(METHODS) and len(v)==9
    p = np.array([[project(x) for x in branch] for branch in raw])
    d = p[:,1:]-p[:,[0]]
    expected = [*p[:,1],*(project(parent+t) for t in d[:,0])]
    expected += [project(parent+t) for t in d.mean(0)[[1,2,3,4,0]]]
    for forecast,target in zip(v.values(),expected,strict=True):
        np.testing.assert_allclose(forecast,target,atol=1.e-14,rtol=0.)
