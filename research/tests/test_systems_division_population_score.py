import numpy as np
from scripts import systems_division_population_score as assessment


def test_refit_group_has_both_ablations_and_pair_only():
    names = ['earlier','population_alone','population_short','population_first']
    order = names+['earlier+population_alone','population_alone+population_short']
    ix = assessment.refits(order)
    np.testing.assert_equal(ix,[1,2,5])


def test_raw_difference_uses_equal_recordings_and_omissions():
    f = np.array([4,4,7])
    y = np.array([1.,1.,0.])
    bank = np.array([[.9,.8,.8],[.9,.8,.8],[.1,.3,.3]])
    raw = assessment.standalone(f,y,bank)
    for k in ('alone','short'):
        np.testing.assert_allclose(raw[k]['gain'],.055)
        np.testing.assert_allclose(raw[k]['omissions'],[.08,.03])
