import numpy as np
from scripts.atlas1086 import bulk, shared, kernel_model


def test_pooled_direction_and_normalization():
    x=np.array([[4,0],[4,0],[0,2],[0,2],[10,10]],dtype=float)
    raw=bulk(x,np.array([4,4,2,2,20]),np.array([0,0,1,1,2]),2)
    assert raw.shape==(2,2)
    assert raw[0,0]>0>raw[1,0] and raw[0,1]<0<raw[1,1]
    np.testing.assert_allclose(raw,bulk(x*2,np.array([8,8,4,4,40]),np.array([0,0,1,1,2]),2))


def test_equal_team_influence():
    s=shared([np.array([[1.,0.]]),np.array([[0.,1.]]*20)],np.arange(2))
    np.testing.assert_allclose(s,np.eye(2)/2)


def test_kernel_independent_of_other_queries():
    rng=np.random.default_rng(1086)
    x=rng.normal(size=(27,5))
    y=rng.normal(size=(27,3))
    q=rng.normal(size=(8,5))
    np.testing.assert_allclose(kernel_model(x,y,q)[3],kernel_model(x,y,q[3:4])[0])
