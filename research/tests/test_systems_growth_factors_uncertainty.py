import numpy as np
from scripts import systems_growth_factors_uncertainty as m


def test_monotonicity_can_use_only_correct_direction():
    for uncertainty,loss in [([1.,2.,3.],0.),([2.,1.,3.],.2),([2.,2.,3.],.2)]:
        row=m.bounds(np.array([-1.,0.,0.]),np.array([1.,1.,0.]),np.array(uncertainty),
                     np.array([.2,.3,.5]))
        np.testing.assert_allclose(row['constant'],.2)
        assert row['lower']<=loss<=row['upper']
        assert row['upper']-row['lower']<1.e-6


def test_bound_preserves_unusable_rows():
    row=m.bounds(np.array([-5.,.1,-.8]),np.array([0.,-1.,1.]),np.array([0.,1.,3.]),
                 np.array([.4,.4,.2]))
    # The increasing optimum is infeasible. A shared shift of .1 is best.
    assert row['lower']<=2.14<=row['upper']
    np.testing.assert_allclose(row['constant'],2.14)
