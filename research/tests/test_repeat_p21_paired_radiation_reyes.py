import numpy as np
from repeat_p21_paired_radiation_reyes import integrate_bank, independent_course
from repeat_p21_reyes import reference_rates


def test_uneven_p53_inputs_reproduce_scalar_adaptive_reference():
    p=.5+.4*np.cos(np.arange(22)/.8);q=integrate_bank(reference_rates,p[None,:]);r=independent_course(p)
    np.testing.assert_allclose(q[0],r,rtol=6e-6,atol=2e-6)
