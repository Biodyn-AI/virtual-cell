import numpy as np
from scipy.optimize import lsq_linear
from repeat_p21_paired_radiation_model import box_fit, equation, p53_future


def test_exact_nonnegative_rates_against_independent_bounded_fit():
    rng=np.random.default_rng(42);a=rng.normal(size=(8,10,4));y=rng.normal(size=(8,10));pen=np.array([.01,.25,.25,1.]);prior=np.array([0.,0.,0.,.1]);x=box_fit(a,y,pen,prior)
    for i in range(len(x)):
        ref=lsq_linear(np.vstack([a[i],np.diag(np.sqrt(pen))]),np.r_[y[i],np.sqrt(pen)*prior],bounds=(np.zeros(4),[np.inf,np.inf,np.inf,1.]),tol=1e-12)
        np.testing.assert_allclose(x[i],ref.x,atol=2e-6)


def test_terminal_projection_and_constant_driver_ablation():
    z=np.tile(np.arange(16.),(4,1));d=1+np.cos(z)
    assert p53_future(d).shape==(4,6)
    np.testing.assert_allclose(equation(z,d,'flat'),equation(z,d*2+9,'flat'))
    assert np.isfinite(equation(z,d,'driven')).all()
