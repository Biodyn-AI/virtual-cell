"""Independent enumeration, pooled ridge and projected transfer checks."""
import numpy as np
from scripts import systems_protein_coalitions as model
from scripts import systems_protein_coalitions_verify as review


def test_recover_subset_effects_by_mobius_inversion():
    rng = np.random.default_rng(128)
    query = rng.integers(0,20,(87,5))
    y = rng.normal(size=(87,30))
    coarse,fine = model.net.bins(query)
    np.testing.assert_array_equal(review.bins(query),[coarse,fine])
    for g in (coarse,fine):
        np.testing.assert_allclose(review.effects(g,y),model.net.split(g,y),rtol=0.,atol=2.e-13)


def test_separate_ridge_parameterization():
    rng = np.random.default_rng(369)
    raw = rng.normal(size=(4,4,6,81,53))
    grams = raw@raw.swapaxes(-1,-2)
    expected = model.solve(grams)
    actual = review.solve(grams)
    np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-13)


def test_forecast_rebuild():
    assert model.NAMES==review.NAMES and model.REQUIRED==review.REQUIRED
    rng = np.random.default_rng(615)
    a = rng.random((49,6))
    bank = rng.random((310,49,6))
    weights = rng.normal(size=(10,6,80))
    groups = model.net.bins(rng.poisson(1.7,(49,5)))
    expected = model.forecast(weights,a,model.features(a,bank,groups))
    actual = review.correct(weights,a,bank,groups)
    np.testing.assert_allclose(actual,expected,atol=2.e-13)
