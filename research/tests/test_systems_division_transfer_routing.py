import itertools
import numpy as np
from scripts import systems_division_transfer_routing as m


def test_random_bijection_moments_include_finite_population_correction():
    generator = np.random.default_rng(42)
    a = generator.normal(size=(5,5))
    values = np.array([a[np.arange(5),p].mean() for p in itertools.permutations(range(5))])
    moments = m.random_moments(a)
    np.testing.assert_allclose(moments['mean'],values.mean())
    np.testing.assert_allclose(moments['sd'],values.std())


def test_assignment_loss_minimum_does_not_bound_loss_of_averaged_predictions():
    # The loss of an average differs from averaging the individual losses.
    forecast = np.array([[.5,.8,0.],[.5,.2,1.]])
    loss,mean = m.errors(forecast,np.array([0.,0.]),0)
    np.testing.assert_allclose(loss,[.25,.34,.5])
    np.testing.assert_allclose(mean,.26)
    _,mean = m.errors(forecast,np.array([0.,0.]),1)
    assert mean>loss.min()
    _,mean = m.errors(forecast,np.array([0.,0.]),2)
    assert mean<loss[:2].mean()
    assert .26<min(loss[1:])
