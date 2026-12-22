from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from smad_transfer_v2_pilot import signed_multiplier, coefficients


def test_signed_calibration_uses_identity_and_bounds():
    np.testing.assert_allclose(signed_multiplier(np.array([1.,0.,2.]),np.array([-1.,99.,-2.])), -1)
    assert signed_multiplier(np.array([1.]),np.array([5.]))==2
    assert signed_multiplier(np.zeros(5),np.ones(5))==0


def test_ridge_recovers_exact_unregularized_independent_donors():
    x=np.array([[1.,0.],[0.,2.],[2.,-3.]])
    w=np.array([-.5,1.2])
    np.testing.assert_allclose(coefficients(x,x@w,0.,False),w)


def test_one_pilot_pair_is_excluded_from_its_held_truth():
    from smad_transfer_v2_pilot_score import targets
    x=np.ones((3,6))*10
    good,y,ref=targets(x,"Jeong")
    x[0,3]=40
    good2,change,ref2=targets(x,"Jeong")
    np.testing.assert_array_equal(good,good2)
    np.testing.assert_array_equal(y[0],change[0])
    assert ref2[0,0]>ref[0,0]
    assert change[1,0]>y[1,0] and change[2,0]>y[2,0]
