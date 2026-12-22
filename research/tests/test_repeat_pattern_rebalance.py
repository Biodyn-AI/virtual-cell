"""Calibrate marginal probabilities without changing conditional odds ratios."""
import numpy as np
import pytest

from scripts import repeat_pattern_rebalance as change
from scripts.repeat_pattern_target import BITS, normalize, product


def test_fit_reproduces_target_and_association():
    rng = np.random.default_rng(42)
    source = normalize(rng.uniform(.1, 1., (8, 64)))
    target = rng.uniform(.03, .97, (8, 6))
    fitted = change.transfer(source, target)
    np.testing.assert_allclose(fitted @ BITS, target, atol=1e-9, rtol=0.)
    def odds(law):
        return law[:, 0]*law[:, 3]/(law[:, 1]*law[:, 2])
    np.testing.assert_allclose(odds(source), odds(fitted), atol=1e-10)
    np.testing.assert_allclose(change.transfer(source, source@BITS), source, atol=1e-12)


def test_deterministic_bits():
    source = product(np.full((3, 6), .25))
    p = np.tile([0., .3, .7, .2, 1., 1.], (3, 1))
    np.testing.assert_allclose(change.transfer(source,p), product(p), atol=1e-10)


def test_scale_uses_only_visible_and_paired():
    panel = np.full((2,256,6),4,dtype=int)
    prior = change.reference(panel, panel)
    a = np.full((128,7),4)
    q = np.full((768,7),4)
    y = np.full((128,6),4)
    assert change.weight(a,q,y,prior) == 0.
    np.testing.assert_allclose(change.weight(2*a,2*q,2*y,prior), 1-5/9)
    q[:,4] = 100000
    assert change.weight(a,q,y,prior) == 0.
    with pytest.raises(ValueError):
        change.weight(a,q,np.ones((768,6)),prior)


def test_ablation_and_meaning_of_unit_weight():
    rng = np.random.default_rng(10)
    p = normalize(rng.uniform(.1,1., (12,64)))
    matched = product(rng.uniform(.1,.9,(12,6)))
    field = change.forecasts(p,p,matched,1.)
    np.testing.assert_allclose(field['rebalance'], field['always'])
    np.testing.assert_allclose(field['rebalance']@BITS, matched@BITS, atol=1e-9)
    np.testing.assert_allclose(field['rebalanced_product'], matched, atol=1e-9)
    np.testing.assert_allclose(change.forecasts(p,p,matched,0.)['rebalance'],p,atol=1e-12)
