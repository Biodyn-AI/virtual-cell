import numpy as np
import pytest

from scripts import repeat_five_hierarchical as model
from scripts import repeat_five_enriched as earlier
from scripts.repeat_five_contextual import corrections
from scripts.repeat_five_pattern import BITS


def sample(seed=6):
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(64,.1),(44,13)),rng.integers(0,64,13)


@pytest.mark.parametrize('count',[0,2,4])
def test_subset_solver_against_naive_least_squares(count):
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(5,12,5))
    g = rows.transpose(0,2,1)@rows
    d = np.linspace(.001,.08,4)
    w = model.solve(g,d,count,4.)
    x = np.zeros((60,4+count*5))
    for j in range(5):
        x[j*12:j*12+12,:4] = rows[j,:,:4]
        x[j*12:j*12+12,4+j*count:4+(j+1)*count] = rows[j,:,:count]
    reg = np.diag(np.sqrt(np.r_[d,np.tile(d[:count]*4,5)]))
    coefficients = np.linalg.lstsq(np.vstack([x,reg]),np.r_[rows[:,:,4].ravel(),np.zeros(len(reg))],rcond=None)[0]
    expected = np.tile(coefficients[:4],(5,1))
    expected[:,:count] += coefficients[4:].reshape(5,count)
    np.testing.assert_allclose(w,expected,rtol=0,atol=2.e-11)


def test_features_and_public_removal():
    p,y = sample()
    f = model.features(p)
    assert f.shape==(67,13,64)
    expected = corrections(p[:36]).reshape(7,8,13,64)[:,:3].reshape(21,13,64)
    np.testing.assert_allclose(f[37:58],expected,atol=1.e-14)
    newer = p.copy()
    newer[34:36] = p[:2]
    g = model.features(newer)
    ids = model.columns(5)
    np.testing.assert_array_equal(f[ids],g[ids])
    assert not np.array_equal(f,g)
    with pytest.raises(ValueError):
        model.moments(p,y-64)


def test_exclusion_and_replay_of_original_fit():
    p,y = sample()
    grams = {'a':model.moments(p,y),'b':model.moments(*sample(8))}
    old = earlier.moments(p,y)
    keep = np.r_[:36,43,44]
    np.testing.assert_allclose(grams['a'][:,:,np.r_[:37,67],:][:,:,:,np.r_[:37,67]],old[:,:,keep,:][:,:,:,keep],atol=2.e-15)
    theta = model.fit(grams,'b')
    grams['b'][:] = np.nan
    np.testing.assert_array_equal(theta,model.fit(grams,'b'))
    np.testing.assert_array_equal(theta[3,0],theta[3,1])
    prior = earlier.fit({'a':old},None)
    current = model.fit_previous(grams,'b')
    np.testing.assert_allclose(current,prior[-1][:,:,keep[:-1]],atol=1.e-10)
    q = model.predict(p,theta)
    assert q.shape==(8,13,64) and q.min()>=0.
    np.testing.assert_allclose(q.sum(2),1.,atol=1.e-12)
    np.testing.assert_allclose(q[-2]@BITS,q[-1]@BITS,atol=1.e-12)


def test_columns_and_held_study_validation():
    assert set(model.columns(2))==set(range(64))-{36,61,62,63}
    assert set(model.columns(5))==(set(range(67))-{34,35}-set(range(49,58)))
    for k in (0,1,3,4,6):
        np.testing.assert_array_equal(model.columns(k),np.arange(64))
    with pytest.raises(ValueError):
        model.fit({},'z')
