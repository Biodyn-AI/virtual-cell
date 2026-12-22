import numpy as np
import pytest
import torch

from scripts.repeat_five_covariance import correlation, joint, predict_joint, combine, METHODS
from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared, predict, solve
from scripts.repeat_percentile_projection import project


def explicit(a,b,e,c):
    """Whiten each row of a single augmented design with all person coefficients."""
    n,m,t,k = a.shape
    x = np.zeros((n,t,m,n+1,m,k))
    for person in range(n):
        for j in range(m):
            x[person,:,j,0,j] = a[person,j]
            x[person,:,j,1+person,j] = b[person,j]
    w = np.linalg.inv(np.linalg.cholesky(c))
    matrix = (w @ x.reshape(n,t,m,-1)).reshape(n*t*m,-1)
    target = (e@w.T).ravel()
    width = matrix.shape[1]
    direct = np.linalg.lstsq(np.vstack([matrix,np.eye(width)]),
                             np.r_[target,np.zeros(width)],rcond=None)[0]
    return direct.reshape(n+1,m,k)


def test_whitened_system_including_both_local_and_shared_parameters():
    rng = np.random.default_rng(42)
    a,b = rng.normal(size=(2,3,6,9,3))
    e = rng.normal(size=(3,9,6))
    v = rng.normal(size=(6,6))
    c = v@v.T+.2*np.eye(6)
    g,u = joint(a,b,e,c)
    np.testing.assert_allclose(np.concatenate([g[None],u]),explicit(a,b,e,c),atol=5.e-13,rtol=0.)
    with pytest.raises(ValueError):
        joint(a,b,e,-c)
    with pytest.raises(ValueError):
        joint(a,b,e,c+np.tril(np.ones_like(c),-1))


def test_identity_recovers_two_level_fit():
    rng = np.random.default_rng(147)
    a,b = rng.normal(size=(2,4,6,20,7))
    e = rng.normal(size=(4,20,6))
    actual = joint(a,b,e,np.eye(6))
    expected = solve(*(torch.tensor(x) for x in (a,b,e)))
    for v,w in zip(actual,expected,strict=True):
        np.testing.assert_allclose(v,w.numpy(),atol=2.e-13,rtol=0.)


def test_error_correlation_centers_each_block_and_handles_constants():
    rng = np.random.default_rng(391)
    e = rng.normal(size=(12,128,6))
    e[:,:,2] = e[:,:,0]
    e[:,:,3] = 4.
    shifted = e+rng.integers(-5,5,(12,4,1,6)).repeat(32,axis=2).reshape(e.shape)
    r = correlation(e)
    np.testing.assert_allclose(correlation(shifted),r,atol=2.e-14)
    np.testing.assert_array_equal(r[3],np.eye(6)[3])
    assert r[0,2]==pytest.approx(1.)
    independent = correlation(e,39101)
    assert abs(independent[0,2])<.1
    np.testing.assert_array_equal(independent,correlation(e,39101))


def test_identity_and_query_order_for_unequal_lengths():
    torch.manual_seed(391)
    model = Shared(RankNet()).double().eval()
    x = [torch.randint(0,6,(128+i,5)).double() for i in [31,21,32]]
    y = torch.randint(0,5,(3,128,6)).double()
    r = correlation(np.random.default_rng(23).normal(size=(3,128,6)))
    original = predict_joint(model,x,y,[np.eye(6),r])
    rev = [torch.cat((z[:128],z[128:].flip(0))) for z in x]
    other = predict_joint(model,rev,y,[r])
    with torch.inference_mode():
        baseline = predict(model,x,y)
    for i,expected in enumerate(baseline):
        np.testing.assert_allclose(original[0][i],expected.numpy(),atol=2.e-12,rtol=0.)
        np.testing.assert_allclose(original[1][i],other[0][i][::-1],atol=2.e-12,rtol=0.)


def test_projection_and_update_placement():
    rng = np.random.default_rng(21)
    parent = project(rng.random((64,6)))
    raw = rng.random((2,2,4,64,6))
    estimates = combine(parent,raw)
    assert list(estimates)==list(METHODS)
    p = [[project(x) for x in branch] for branch in raw.mean(1)]
    for j,key in enumerate(METHODS[:2]):
        np.testing.assert_allclose(estimates[key],p[j][1],atol=1.e-14)
    target = project(parent+.5*(p[0][1]-p[0][0]+p[1][1]-p[1][0]))
    np.testing.assert_allclose(estimates[METHODS[-1]],target,atol=1.e-14)
    assert all(v.shape==parent.shape and v.min()>=0 and v.max()<=1 for v in estimates.values())
