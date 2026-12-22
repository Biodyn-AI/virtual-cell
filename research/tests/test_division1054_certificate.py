import numpy as np
from scripts import division1054_certificate as audit


def test_tangent_bound_compares_against_all_tied_thresholds():
    scores = np.array([3.,1.,3.,1.])
    y = np.array([1.,0.,0.,1.])
    w = np.full(4,.25)
    for proposal in (np.full(4,.5),np.array([.8,.2,.8,.2])):
        loss,tangent = audit.lower(scores,y,w,proposal)
        assert abs(loss-w@((proposal-y)**2))<1.e-14
        assert tangent<=.25+1.e-14 and .25<=loss+1.e-14
        if proposal[0]==.5:
            assert abs(tangent-.25)<1.e-14


def test_slope_certificate_stays_valid_away_from_the_optimum():
    scores = np.array([1.,2.,3.,4.])
    y = np.array([0.,1.,0.,1.])
    w = np.array([.1,.2,.3,.4])
    optimum = np.array([0.,.4,.4,1.])
    for candidate in (optimum,np.array([.2,.3,.7,.9])):
        loss,tangent = audit.lower(scores,y,w,candidate)
        assert tangent<=.12+1.e-14<=loss+2.e-14
    np.testing.assert_allclose(audit.lower(scores,y,w,optimum),[.12,.12])
