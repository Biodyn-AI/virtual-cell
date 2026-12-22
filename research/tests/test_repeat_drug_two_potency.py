import numpy as np
import pytest

from repeat_drug_dose import normalize, sigmoid_states
from repeat_drug_two_potency import infer


def test_collapsed_separation_reconstructs_original_response():
    doses = np.array([[-3., -2.7, -2.4, -1.6, -1.], [1., 2., 4., 7., 8.]])
    neighbors = np.array([[1.02, .89, .64, .13], [.96, 1.03, .86, .73]])
    scaled = (doses-doses[:,:1])/(doses[:,-1:]-doses[:,:1])
    center, weight = sigmoid_states(scaled, neighbors, .1)
    expected = (center*normalize(weight)).sum(axis=1)
    modeled = infer(doses, neighbors, separations=(0.,), noise=.1)
    np.testing.assert_allclose(modeled["mean"], expected, atol=2e-14)
    np.testing.assert_array_equal(modeled["mean"], modeled["single_mean"])


def test_affine_log_dose_invariance_and_row_order():
    doses = np.array([[1.,2.,3.,5.,8.],[-5.,-4.,-3.,-2.,-1.]])
    curves = np.array([[.91,.73,.68,.26],[1.04,.99,.6,.51]])
    estimates = infer(doses, curves)
    transformed = infer(10 + 3*doses[::-1], curves[::-1])
    for key in estimates:
        np.testing.assert_allclose(estimates[key], transformed[key][::-1], atol=1e-14)
    assert np.all((estimates["two_fraction"] >= 0) & (estimates["two_fraction"] <= 1))


def test_missing_or_unordered_neighbors_are_rejected():
    with pytest.raises(ValueError):
        infer(np.array([[0.,1.,1.,3.,4.]]), np.ones((1,4)))
    with pytest.raises(ValueError):
        infer(np.arange(5.)[None,:], np.array([[1.,1.,np.nan,.5]]))
