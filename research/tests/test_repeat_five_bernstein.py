import numpy as np
import pytest
from scipy.optimize import minimize

from scripts import repeat_five_bernstein as model
from scripts.repeat_surface_score import GRID


def sample(seed=571, n=2):
    rng = np.random.default_rng(seed)
    y = rng.integers(16, size=(n,96,6))
    def cdf(k):
        return np.sort(rng.random((n,k,6,64)), axis=-1)
    return cdf(96), cdf(32), y


def test_cutpoints_exclude_each_inner_block():
    _, _, y = sample()
    u, outer = model.frequencies(y)
    truth = y[...,None] <= GRID[:-1]
    np.testing.assert_allclose(outer, truth.mean(1,keepdims=True))
    for j in range(3):
        keep = np.arange(96)//32 != j
        expected = truth[:,keep].mean(1)
        np.testing.assert_allclose(u[:,32*j], expected)
        shifted = y.copy()
        shifted[:,~keep] += 100
        np.testing.assert_array_equal(model.frequencies(shifted)[0][:,~keep], u[:,~keep])
    with pytest.raises(ValueError):
        model.frequencies(y[:,:64])


def test_identity_and_shrinkage_are_nested():
    p, _, y = sample()
    u, _ = model.frequencies(y)
    z = model.basis(p,u)
    np.testing.assert_allclose(z.sum(-1),1.,atol=1.e-14)
    for alpha in (0., .3, 1.):
        surface = (1-alpha)*np.arange(4)[:,None]/3+alpha*np.arange(3)[None,:]/2
        np.testing.assert_allclose(z@surface.ravel(),(1-alpha)*p+alpha*u,atol=1.e-14)


@pytest.mark.parametrize('tied',[True,False])
def test_optimum_agrees_with_literal_convex_combination(tied):
    # Solve over all possible upward-closed level sets using a generic optimizer.
    vertices = model.vertices(tied)
    assert vertices.shape == (3 if tied else 33,12)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(90,12))
    y = rng.normal(size=90)
    q = a.T@a+.5*np.eye(12)
    b = a.T@y
    def loss(c):
        return c@q@c-2*c@b
    reference = minimize(lambda v:loss(v@vertices)/90,np.full(len(vertices),1/len(vertices)),
                         bounds=[(0.,1.)]*len(vertices),method='SLSQP',
                         constraints=[dict(type='eq',fun=lambda v:v.sum()-1.)],
                         options={'ftol':1.e-13,'maxiter':500})
    assert reference.success
    solution, gap = model.solve(q,b,tied)
    assert gap<1.e-8 and abs(loss(solution)-90*reference.fun)<1.e-7
    if tied:
        assert np.all(np.ptp(solution.reshape(4,3),axis=1)<1.e-14)


def test_controlled_predictions_and_coefficient_order():
    inner, query, y = sample()
    estimates, tables, gap = model.calibrate(inner, query, y)
    assert estimates.shape==(2,8,32,6,64) and gap<1.e-8
    assert estimates.min()>=0 and estimates.max()<=1
    assert np.diff(estimates,axis=-1).min()>-1.e-12
    assert all(tables[k].shape==(3,6,4,3) for k in ('base','weak','strong','tied','rotated'))
    _, support = model.frequencies(y)
    z = model.basis(query,support)
    c = tables['base'].reshape(3,6,12)
    for j, rows in [(0,c[:1]),(6,c[:0:-1]),(7,c[1:])]:
        np.testing.assert_allclose(estimates[:,j],np.einsum('ncmtk,nmk->ncmt',z,rows),atol=1.e-13)
    np.testing.assert_allclose(estimates[:,2],query+(support-query)*tables['shrink'][None,None,:,None],atol=1.e-13)
    reversed_query = model.calibrate(inner,query[:,::-1],y)
    np.testing.assert_allclose(estimates,reversed_query[0][:,:,::-1],atol=1.e-13)
    for key in tables:
        np.testing.assert_array_equal(tables[key],reversed_query[1][key])


def test_same_probability_and_support_is_well_defined():
    y = np.zeros((2,96,6))
    x = np.ones((*y.shape,64))
    p,tables,_ = model.calibrate(x,x[:,:32],y)
    np.testing.assert_allclose(p,1.,atol=1.e-14)
    np.testing.assert_array_equal(tables['shrink'],np.zeros(6))


def test_invalid_training_inputs_are_rejected():
    inner, query, y = sample()
    with pytest.raises(ValueError):
        model.calibrate(inner,query[1:],y)
    inner[0,2,3,7] = np.nan
    with pytest.raises(ValueError):
        model.calibrate(inner,query,y)
