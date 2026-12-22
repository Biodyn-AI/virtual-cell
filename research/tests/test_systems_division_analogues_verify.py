import numpy as np
from scripts import systems_division_analogues_verify as verifier


def test_reviewer_detects_coefficient_corruption():
    x = np.array([[1.,0.],[1.,2.],[2.,1.]])
    y = np.array([3.,2.,-1.])
    ids = np.array([1,0,1])
    weight = np.array([[.5,1.25],[1.,1.]])
    expected = []
    for row in weight:
        w = row[ids]
        w = w/w.mean()
        expected.append(np.linalg.solve((x.T*w)@x+np.eye(2),x.T@(w*y)))
    coef = np.array(expected)
    assert verifier.stationarity(x,y,ids,weight,coef)<1.e-12
    coef[1,0] += .001
    assert verifier.stationarity(x,y,ids,weight,coef)>.001


def test_pilot_only_standardization():
    v = np.array([[1.,0.],[3.,1.],[2.,5.]])
    np.testing.assert_array_equal(verifier.distances(v,2),[[13.,5.]])
