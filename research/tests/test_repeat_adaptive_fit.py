import numpy as np
import pytest

from scripts import repeat_adaptive_fit as train


def test_equal_acquisition_mass_and_no_omitted_group():
    sites = np.array(['a','a','a','a','b','b'])
    pools = np.array(['1','1','2','2','1','3'])
    weights = train.balance(sites,pools,('a','1'))
    np.testing.assert_array_equal(weights,[0,0,.25,.25,.25,.25])
    np.testing.assert_allclose(train.balance(sites,pools,('b',None)),[.25,.25,.25,.25,0,0])
    np.testing.assert_allclose(train.balance(sites,pools),[.125,.125,.125,.125,.25,.25])
    with pytest.raises(ValueError):
        train.balance(sites,pools,('a','9'))


def test_held_targets_cannot_change_predictions():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4,9,6,9))
    z[...,0] = 1.
    err = rng.normal(size=(4,9,6,5,7))
    gram = err@err.swapaxes(-1,-2)
    weight = np.array([0.,.25,.25,.5])
    fit = train.train(z,gram,weight)
    gram[0] = np.nan
    assert train.train(z,gram,weight)==fit
    assert list(fit)==['fixed','common','sparsity','adaptive']
