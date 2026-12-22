from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_relaxation_matches_analytic_step_and_constant_stocks():
    from reentry_expression import relax
    t=np.linspace(0,12,25)
    drivers=np.tile([1.,3.],(len(t),1))
    output=relax(drivers, .5, 4., 1.)
    np.testing.assert_allclose(output[:,0],1.)
    np.testing.assert_allclose(output[:,1],3.-2.*2**(-t/4.))


def test_vectorized_synthesis_matches_nonnegative_reference():
    from reentry_expression import synthesis
    x=np.random.default_rng(24).uniform(0,1,(7,3))
    y=np.random.default_rng(25).normal(size=(7,9))
    a=synthesis(x,y,.12)
    X=np.vstack([x,np.sqrt(.12)*np.eye(3)])
    target=np.vstack([y,np.full((3,y.shape[1]),np.sqrt(.12))])
    for j in range(y.shape[1]):
        np.testing.assert_allclose(a[:,j],nnls(X,target[:,j])[0],atol=1.e-8)


def test_conditioning_never_uses_a_future_measurement():
    from reentry_expression import calibrate_prefix
    t=np.arange(0,25.)
    donor=np.array([.05*t,.001*t**2])
    h=np.array([0.,4.,8.,13.,18.,24.])
    y=donor[:,h.astype(int)].copy()
    p=calibrate_prefix(t,donor,h,y)
    y[:,3:]=100.
    q=calibrate_prefix(t,donor,h,y)
    for name in p:
        np.testing.assert_equal(p[name],q[name])


def test_protein_filter_conserves_baseline_and_supports_distinct_turnover_rates():
    from reentry_expression_protein import protein_curve
    t=np.arange(0.,24.25,.25)
    rna=np.tile(np.log2(np.ones(len(t))*2),(2,1))
    held=protein_curve(rna,np.array([2.,8.]))
    assert np.all(held[:,0]==0)
    np.testing.assert_allclose(held[:,32],np.log2(2.-2.**(-8./np.array([2.,8.]))))
