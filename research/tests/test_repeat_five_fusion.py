"""Cross-cohort probability fusion uses only uncalibrated historical forecasts."""
import numpy as np
import pytest

from scripts import repeat_five_fusion as model
from scripts import repeat_five_pattern as old


def example(seed=1,n=36):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(64),size=(36,n))
    return p,rng.integers(0,64,n)


def test_centroid_and_deviation_partition_exact_person_loss_and_earlier_statistics():
    p,codes = example()
    stats = model.moments(p,codes)
    assert stats.shape==(2,2,6,37,37)
    full = stats[0].sum(0)
    ids = np.r_[:26,36]
    np.testing.assert_allclose(full[:,ids,:][:,:,ids],old.moment(p[:26],codes),atol=2.e-15)
    for i in [3,20,35]:
        error = p[i]-np.eye(64)[codes]
        for j,part in enumerate([error.mean(0,keepdims=True),error-error.mean(0)]):
            direct = (part**2).sum(1).mean()
            g = stats[0,j].sum(0)
            assert g[i,i]+g[-1,-1]-2*g[i,-1]==pytest.approx(direct,abs=1.e-13)


def test_no_effect_of_malformed_held_response_and_equivalence_of_unsplit_solutions():
    grams = {s:model.moments(*example(i)) for i,s in enumerate('abcd')}
    coef = model.fit(grams,'d')
    grams['d'][:]=np.nan
    np.testing.assert_array_equal(coef,model.fit(grams,'d'))
    assert coef.shape==(7,2,6,36)
    np.testing.assert_array_equal(coef[0,0],coef[0,1])
    earlier = np.mean([grams[k][0].sum(0) for k in 'abc'],0)
    h = earlier[2:].sum(0)
    expected = np.linalg.solve(h[:36,:36]+.0001*np.eye(36),h[:36,-1])
    np.testing.assert_allclose(coef[0,1,4],expected,atol=1.e-12)
    assert not coef[1,:,:,26:34].any() and not coef[2,:,:,34:].any() and not coef[3,:,:,26:].any()
    assert not np.array_equal(coef[-1,0],coef[-1,1])


def test_subjectwise_output_is_normalized_and_output_product_preserves_marginals():
    p,codes = example(n=29)
    grams = {s:model.moments(*example(i)) for i,s in enumerate('abc')}
    fits = model.fit(grams,None)
    a = model.predict(p,fits)
    assert a.shape==(8,len(codes),64) and a.min()>=0 and a.max()<=1
    np.testing.assert_allclose(a.sum(2),1.,atol=1.e-13)
    np.testing.assert_allclose(a[-2]@old.BITS,a[-1]@old.BITS,rtol=0.,atol=2.e-13)
    np.testing.assert_allclose(a[:,::-1],model.predict(p[:,::-1],fits),atol=1.e-13)
    single = model.predict(p[:,:1],fits)
    np.testing.assert_allclose(single.sum(2),1.,atol=1.e-13)


def test_reject_held_features_and_wrong_roster():
    p,codes = example()
    with pytest.raises(ValueError):model.moments(np.vstack([p,p[:8]]),codes)
    with pytest.raises(ValueError):model.moments(p,codes+64)
    with pytest.raises(ValueError):model.fit({'x':model.moments(p,codes)},'invalid')
    p[1,2,3]=-1.
    with pytest.raises(ValueError):model.moments(p,codes)


def test_archived_probability_roundoff_and_material_excess():
    p = np.zeros((36,3,64))
    p[:,:,0] = 1.
    p[11,0,0] += 1.6e-14
    original = p.copy()
    model.validate(p)
    np.testing.assert_array_equal(original,p)
    p[11,0,0] = 1.+1.e-11
    with pytest.raises(ValueError):model.validate(p)
