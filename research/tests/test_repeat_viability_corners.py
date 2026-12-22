"""Small independent examples for the study 554 sparse screen."""
import io
import numpy as np
import pytest
import torch
from scripts import repeat_viability_corners as c


def test_only_corners_are_requested():
    grid = np.arange(36, dtype=float).reshape(4,3,3)
    grid.reshape(4,9)[:,[1,3,4,5,7]] = np.nan
    grid[1] = np.nan
    fp = io.BytesIO()
    np.save(fp, grid)
    fp.seek(0)
    actual = c.read_corners(fp, 4, np.array([0,2,3]))
    np.testing.assert_array_equal(actual, [[0,2,6,8],[18,20,24,26],[27,29,33,35]])
    for indices in ([0,1],[0,0],[2,0],[4]):
        fp.seek(0)
        with pytest.raises(ValueError):
            c.read_corners(fp, 4, np.array(indices))


def test_packing_order_and_orientation():
    x = np.arange(12.).reshape(2,2,3)
    y = np.arange(18.).reshape(2,3,3)
    z = c.augment(x,c.corners(y))
    np.testing.assert_array_equal(z[2], [3,4,5,0,1,2,0,6,2,8])
    obs, target, query, mode = next(c.tabular(x,y,x,c.corners(y)))
    assert mode == 'raw'
    np.testing.assert_array_equal(obs, z)
    np.testing.assert_array_equal(obs, query)
    np.testing.assert_array_equal(target[2], [3,1,4,7,5])
    np.testing.assert_array_equal(c.combine(target,x,False), c.hidden(y))
    with pytest.raises(ValueError):
        c.augment(x,y)


def test_tiny_grid_and_unstable_endpoints():
    x = np.array([[[100,95,80],[90,90,90]], [[1,1,10],[80,100,60]]],float)
    u = c.coordinate(x,'effect')
    np.testing.assert_allclose(u, [[.3,.5],[.5,.5-200/2100]])
    np.testing.assert_array_equal(c.coordinate(x,'unshrunk'), [[.25,.5],[.5,0.]])
    points = np.array([[10,20,50,80]]*2)
    W = c.bilinear(x,'effect')
    np.testing.assert_allclose(W.sum(-1),1.)
    np.testing.assert_allclose(W[0] @ points[0],[15,22,30,38,65])
    assert np.min(W) >= 0.


def test_kernel_and_net_transpose_and_replication():
    rng = np.random.default_rng(42)
    x = rng.uniform(5,105,(12,2,3))
    y = rng.uniform(5,95,(12,3,3))
    site = np.repeat([0,1],6)
    pairs = np.arange(12)//2
    d = c.corners(y)
    theta = np.zeros(3)
    weights = c.kernel(torch.zeros(3,dtype=torch.float64), c.geometry(x)).numpy()
    np.testing.assert_allclose(weights.shape,(12,5,4))
    np.testing.assert_allclose(weights[0],c.gp(x[:1],theta)[0])
    for name in c.MODES:
        states = c.fit(x,y,pairs,site,name,theta,steps=2,seeds=[1])
        direct = c.predict(states,x,d,site,name,theta)
        reverse = c.predict(states,x[:,::-1],d[:,[0,2,1,3]],site,name,theta)
        np.testing.assert_allclose(direct, reverse[:,[1,0,2,4,3]],atol=2.e-5,rtol=0.)
        np.testing.assert_array_equal(direct,c.predict(states,x,d,site,name,theta))
        if name == 'corner_blind':
            np.testing.assert_array_equal(direct,c.predict(states,x,d+3.,site,name,theta))
        assert np.isfinite(direct).all()
