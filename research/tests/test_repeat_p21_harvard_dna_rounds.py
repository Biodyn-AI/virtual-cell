import numpy as np
from repeat_p21_harvard_dna_rounds import conditional_rho


def test_a_nuclear_size_only_signal_has_no_estimable_residual_rank_association():
    area = np.array([4.,1.,3.,5.,2.])
    truth = 2*area
    assert conditional_rho(truth, -area, area) == 0


def test_an_independent_rank_pattern_is_retained_and_its_sign_is_preserved():
    area = np.array([1.,2.,3.,4.,5.])
    truth = np.array([4.,1.,3.,5.,2.])
    assert np.isclose(conditional_rho(truth,-truth,area),-1)
