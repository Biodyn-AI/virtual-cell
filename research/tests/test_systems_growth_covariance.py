"""956. Exact small conditional covariance and joint dependence."""
import numpy as np
from scripts import systems_growth_covariance as model


def test_conditional_against_dense_solve():
    rng = np.random.default_rng(956)
    rows = rng.normal(size=(83,8,9))*15
    rows[::5,1,:] = np.nan
    center,scale,load,noise = model.basis(rows)
    assert np.min(np.linalg.eigvalsh(noise))>=.2-1.e-10
    for use_middle in (True,False):
        idx = np.array([0,2,4,5])
        z = rng.normal(size=(4,9))
        shift,uncertainty = model.condition(load,noise,idx,z,use_middle)
        from scipy.linalg import block_diag
        design = load.reshape(72,-1)
        cov = design@design.T+block_diag(*noise)
        ref = ((idx[:,None]*9)+np.arange(9)).ravel()
        if use_middle:
            ref = idx*9+4
            z = z[:,[4]]
        test = np.array([1,3,6,7])
        y = test*9+4
        reg = cov[np.ix_(y,ref)]@np.linalg.inv(cov[np.ix_(ref,ref)])
        np.testing.assert_allclose(shift[test],reg@z.ravel(),atol=1.e-11)
        expected = np.diag(cov[np.ix_(y,y)]-reg@cov[np.ix_(ref,y)])
        np.testing.assert_allclose(uncertainty[test]**2,expected,atol=1.e-11)
    assert np.min(scale)>=5 and center.shape==(8,9)


def test_centers_exclude_neighbors():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(180,6,9))*15
    donor = x[0,:4].copy()
    i = np.arange(4)
    load,noise = model.basis(x[1:])[2:]
    before=[model.condition(load,noise,i,donor,k)[0][5] for k in (False,True)]
    donor[:,1] += 5.
    after=[model.condition(load,noise,i,donor,k)[0][5] for k in (False,True)]
    assert before[1]==after[1] and abs(before[0]-after[0])>1.e-4
