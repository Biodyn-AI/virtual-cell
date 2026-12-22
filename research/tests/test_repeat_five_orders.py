import numpy as np
import pytest

from scripts import repeat_five_orders as model
from scripts.repeat_five_pattern import moment, parameters, apply, BITS, ORDER


def sample(seed=4,n=20):
    rng=np.random.default_rng(seed)
    return rng.dirichlet(np.full(64,.05),(34,n)),rng.integers(0,64,n)


def test_reference_system_in_raw_features():
    # Build every dummy block explicitly. Only this test pays the cost of the full solve.
    rng=np.random.default_rng(42)
    a=rng.normal(size=(5,30,7))
    gram=a.transpose(0,2,1)@a
    w=model.solve(gram,.001)
    design=np.zeros((150,36))
    for j in range(5):
        rows=slice(j*30,j*30+30)
        design[rows,:6]=a[j,:,:-1]
        design[rows,(j+1)*6:(j+2)*6]=a[j,:,:-1]
    penalties=np.sqrt([.0001]*6+[.001]*30)
    coef=np.linalg.lstsq(np.vstack([design,np.diag(penalties)]),
                         np.r_[a[:,:,-1].ravel(),np.zeros(36)],rcond=None)[0].reshape(6,6)
    np.testing.assert_allclose(w,coef[0]+coef[1:],rtol=0.,atol=2.e-11)


def test_aliased_columns_and_permutations():
    rng=np.random.default_rng(2)
    a=rng.normal(size=(3,24,7))
    a[:,:,2:6]=a[:,:,:1]
    gram=a.transpose(0,2,1)@a
    w=model.solve(gram,.0001)
    np.testing.assert_allclose(w[:,0],w[:,4],atol=1.e-9)
    np.testing.assert_allclose(w[::-1],model.solve(gram[::-1],.0001),atol=2.e-11)
    assert np.isfinite(w).all()


def test_exclusion_removals_and_old_forecast():
    g={}
    originals={}
    for i,site in enumerate(('a','b','c')):
        p,y=sample(i)
        g[site]=model.moments(p,y)
        originals[site]=moment(p[:26],y)
        ids=np.r_[:26,34]
        reduced=g[site][:,ids,:][:,:,ids]
        groups=np.array([reduced[ORDER[1:]==k].sum(0) for k in range(1,7)])
        np.testing.assert_allclose(groups,originals[site],atol=2.e-14)
    weights=model.fit(g,'c')
    assert weights.shape==(7,63,34)
    g['c'][:]=np.nan
    np.testing.assert_array_equal(weights,model.fit(g,'c'))
    assert not weights[4,:,27].any() and not weights[5,:,26:].any()
    assert np.unique(weights[0],axis=0).shape[0]==6
    assert np.unique(weights[1],axis=0).shape[0]==3
    assert np.unique(weights[-1],axis=0).shape[0]>6
    simple=model.separate(g,'c')
    old=apply(p[:26],parameters(originals,'c'))[1]
    np.testing.assert_allclose(model.probability(p,simple),old,atol=1.e-12)
    with pytest.raises(ValueError):model.fit(g,'x')
    with pytest.raises(ValueError):model.fit({'c':g['c']},'c')


def test_marginal_control_and_cell_order():
    p,y=sample()
    w=model.fit({'a':model.moments(p,y)},None)
    out=model.predict(p,w)
    assert out.shape==(8,len(y),64) and out.min()>=0 and out.max()<=1
    np.testing.assert_allclose(out.sum(2),1.,atol=1.e-13)
    np.testing.assert_allclose(out[-1]@BITS,out[-2]@BITS,atol=1.e-13)
    np.testing.assert_allclose(out[:,::-1],model.predict(p[:,::-1],w),atol=1.e-13)
    with pytest.raises(ValueError):model.moments(p,y+64)
    with pytest.raises(ValueError):model.predict(p,w[:6])
    with pytest.raises(ValueError):model.moments(p[:33],y)
    p[0,2,1]=np.nan
    with pytest.raises(ValueError):model.predict(p,w)



def test_archived_probability_roundoff_and_material_excess():
    p = np.zeros((34,3,64))
    p[:,:,0] = 1.
    p[11,0,0] += 1.6e-14
    original = p.copy()
    model.validate(p)
    np.testing.assert_array_equal(original,p)
    p[11,0,0] = 1.+1.e-11
    with pytest.raises(ValueError):model.validate(p)
