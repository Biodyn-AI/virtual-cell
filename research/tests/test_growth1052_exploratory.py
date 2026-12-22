"""Paired differences against the same previously registered baselines."""
import numpy as np
from scripts.growth1052_exploratory import contrast


def test_difference_of_gains_and_reversal():
    # Nominee MAE 6, candidate MAE 8, reference MAE 9. Difference is +1.
    short = np.array([[2.,3.],[1.,2.],[3.,1.],[2.,4.],[1.,1.]])
    long = np.array([[1.,2.],[3.,1.],[1.,3.]])
    r = contrast(short,long,6.,3,0,1)
    assert r['candidate']==8. and r['reference']==9. and r['gain']==1.
    assert r['negative']==1 and r['worst_deletion']==-2.
    s = contrast(short,long,6.,3,1,0)
    np.testing.assert_allclose(s['fixed_ci']['0.975'],-np.array(r['fixed_ci']['0.975'])[::-1])


def test_remove_only_the_named_control_keep_its_mixtures():
    from scripts.growth1052_exploratory import other_field
    choices = np.array([[1.,2.,1.4],[2.,2.,2.],[3.,1.,1.1],[.5,.9,.7]])
    prior = np.array([[1.5,1.8],[1.8,1.9],[2.,2.],[.6,.8]])
    r = other_field(choices,prior,0,2)
    np.testing.assert_allclose(r['all']['gain'],.4)
    np.testing.assert_allclose(r['matched']['gain'],.4)
    np.testing.assert_allclose(r['all']['worst_deletion'],-.2)
