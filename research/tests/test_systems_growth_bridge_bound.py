"""Small exact checks for the post hoc lower bound."""
from fractions import Fraction
import numpy as np
from scripts import systems_growth_bridge_bound as bound


def test_exact_small_projection():
    assert bound.solve([[2,5],[1,-1]],[3,5])==[Fraction(4),Fraction(-1)]


def test_two_strata_equal_pair_weight():
    start = np.zeros(5)
    extra = np.array([0.,0.,1.,1.,1.])[:,None]
    target = np.array([1.,3.,1.,5.,7.])
    # Each stratum can choose its own median. Irreducible pair errors are 1 and 2.
    cert = bound.check(target,start,extra,np.array(['a','a','b','b','b']))
    assert 1.49999999 < cert['mae_lower'] <= 1.5
    assert cert['dimensions']==2
    exact = bound.check(3.-extra[:,0],start,extra,np.arange(5))
    assert abs(exact['mae_lower'])<1.e-12


def test_upper_rounds_outward():
    q = bound.upper(np.array([1.,2.,3.]),np.array([[2.,2.],[2.,2.],[3.,5.]]),np.ones(3))
    assert Fraction(q)>=Fraction(2,3) and q<.666666667
