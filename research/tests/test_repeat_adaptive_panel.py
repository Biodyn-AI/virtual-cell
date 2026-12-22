"""Synthetic checks of distribution mixing without a receiving cohort."""
import numpy as np
import pytest
from scipy.optimize import check_grad

from scripts import repeat_adaptive_panel as model


def sample(seed=4):
    rng = np.random.default_rng(seed)
    x = rng.poisson(1.7,(128,7))
    y = rng.poisson(3,(128,6))
    query = rng.poisson(1.3,(9,7))
    raw = rng.random((len(model.EXPERTS),9,6,len(model.WIDTHS)))
    return x,y,query,np.sort(raw,axis=-1),rng.poisson(3,(9,6))


def test_features_are_equivariant_and_reference_order_independent():
    x,y,q,f,_ = sample()
    base = model.features(x,y,q,f)
    np.testing.assert_allclose(model.features(x[::-1],y[::-1],q[::-1],f[:,::-1]),base[::-1],atol=1.e-12)
    assert base.shape[:2]==(9,6)
    assert np.isfinite(model.features(0*x,0*y,q,f)).all()
    with pytest.raises(ValueError):
        model.features(x[:16],y[:16],q,f)
    with pytest.raises(ValueError):
        model.features(x,y,q,f[:-1])


def test_gram_matches_direct_weighted_squared_error():
    x,y,q,f,target = sample()
    gram = model.moments(f,target)
    w = np.arange(1,len(f)+1,dtype=float)
    w /= w.sum()
    truth = target[...,None] <= model.GRID[:-1]
    direct = ((np.tensordot(w,f,axes=1)-truth)**2) @ model.WIDTHS
    np.testing.assert_allclose(w@gram@w,direct,atol=2.e-14)


def test_softmax_objective_gradient():
    rng = np.random.default_rng(216)
    z = rng.normal(size=(11,4))
    a = rng.normal(size=(11,3,3))
    gram = a@a.transpose(0,2,1)
    w = np.full(11,1/11)
    def evaluate(theta):
        return model.objective(theta,z,gram,w)
    theta = rng.normal(size=12)
    error = check_grad(lambda t:evaluate(t)[0],lambda t:evaluate(t)[1],theta)
    assert error < 2.e-6


def test_fit_moves_to_the_better_expert_and_keeps_profiles_valid():
    x,y,q,f,target = sample()
    f[0] = target[...,None] <= model.GRID[:-1]
    f[1:] = 0.5
    z = model.features(x,y,q,f)
    gram = model.moments(f,target)
    trained = model.fit(z.reshape(-1,z.shape[-1]),gram.reshape(-1,len(f),len(f)),np.full(target.size,1/target.size),'adaptive')
    blended = model.combine(z,f,trained)
    assert blended.shape==f.shape[1:] and np.all(np.diff(blended,axis=-1)>=0)
    assert blended.min()>=0 and blended.max()<=1
    assert np.max(np.abs(blended-f[0]))<0.08
    with pytest.raises(ValueError):
        model.fit(z,gram,np.ones(1),'unknown')


def test_fixed_and_sparsity_controls_ignore_cell_context():
    x,y,q,f,_ = sample()
    z = model.features(x,y,q,f)
    assert np.unique(z[...,:model.COLUMNS['fixed']].reshape(-1,1)).size==1
    for name in ['common','sparsity']:
        block = z[...,:model.COLUMNS[name]]
        np.testing.assert_allclose(block,np.repeat(block[:1],len(q),axis=0))
    assert np.any(z[0]!=z[1])
