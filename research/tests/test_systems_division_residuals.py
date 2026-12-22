import numpy as np
from scripts import systems_division_residuals as m


def test_between_within_is_orthogonal_for_recording_weights():
    x = np.arange(10,dtype=float).reshape(5,2)
    f = np.array([4,4,4,6,6])
    h = np.array([2,4,4,4,4])
    level,residual = m.decompose(x,f,h)
    np.testing.assert_equal(level,[[0,1],[3,4],[3,4],[7,8],[7,8]])
    np.testing.assert_allclose(residual+level,x)
    np.testing.assert_allclose((level.T*np.array([2,2,2,3,3]))@residual,0.)


def test_disagreement_suppressed_and_common_strength_capped():
    left = np.array([1.,-2.,1.,-.3,0.])
    right = np.array([-.7,-1.,3.,1.,1.])
    np.testing.assert_equal(m.agree(left,right),[0.,-1.,1.,0.,0.])


def test_position_permutation_leaves_group_fit_unchanged():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(100,4))
    y = rng.normal(size=100)
    f = np.repeat([1,2],(90,10))
    idx = rng.permutation(len(f))
    np.testing.assert_allclose(m.learn(x,y,f),m.learn(x[idx],y[idx],f[idx]))
