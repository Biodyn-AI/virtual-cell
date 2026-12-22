import numpy as np
import pytest
from scripts import growth1071_verify as audit


def test_rebuild_history_with_tangent_first():
    z = {'values':np.arange(30).reshape(3,10),'history':np.arange(9).reshape(3,3)}
    np.testing.assert_array_equal(audit.history(z),[[9,0,1],[19,3,4],[29,6,7]])


def test_verifier_checks_tangent_and_prior_ids_separately():
    old = np.array([[3.,5.],[4.,5.]])
    tangent = np.array([3.5,2.])
    fresh = np.array([[1.,4.],[4.,4.]])
    win = np.array([[0,0,-1,-2,0],[-2,-2,-2,-2,0]])
    targets = np.array([[1.,1.,3.,3.5,1.],[2.,2.,2.,2.,4.]])
    audit.check_ids(win,old,tangent,fresh,targets)
    win[0,2] = -2
    with pytest.raises(AssertionError):
        audit.check_ids(win,old,tangent,fresh,targets)
