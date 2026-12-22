import numpy as np
from scripts import growth1087_replay as review


def test_source_optimality_detects_attractive_omitted_model():
    p = np.column_stack([np.ones(8),np.zeros(8)])
    y = np.zeros(8)
    w = np.ones(8)/8
    assert review.optimality(p,y,w,np.array([1.,0.]))>.9
    assert review.optimality(p,y,w,np.array([.01,.99]))<.001


def test_alternate_ordering_breaks_ties_consistently():
    x = np.array([[91.,60.,20.,90.,60.,20.],[30.,80.,-15.,30.,80.,-25.]])
    features = review.features(x)
    np.testing.assert_allclose(features[:,6:],[ [36.,60.],[64.,80.]])
    assert features[0,0]>features[0,3] and features[1,2]>features[1,5]
