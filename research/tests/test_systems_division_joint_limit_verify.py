import numpy as np
from scripts.systems_division_joint_limit_verify import certificate


def test_tied_opposite_outcomes_force_quarter_loss():
    lower, upper = certificate(np.array([.4,.4]),np.array([0.,1.]),np.arange(2),
                               np.eye(2),np.full(2,.22),np.full(2,.5),np.array([.5]))
    np.testing.assert_allclose([lower,upper],[.03,.03],atol=1.e-12)


def test_wrong_order_cannot_be_fixed_by_increasing_curve():
    lower, upper = certificate(np.array([.2,.7]),np.array([1.,0.]),np.arange(2),
                               np.array([[.25,.75]]),np.array([.18]),
                               np.ones(1),np.array([.25,.25]))
    np.testing.assert_allclose([lower,upper],[.0075,.0075],atol=1.e-12)
