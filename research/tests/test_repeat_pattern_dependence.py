"""Synthetic checks of joint odds, prescribed marginals and degenerate support."""
import numpy as np
import pytest

from scripts import repeat_pattern_dependence as dep
from scripts.repeat_pattern_target import BITS, product


REFERENCE = np.repeat([0, 1, 2, 3], [56, 8, 8, 56])


def test_known_smoothed_table_and_odds_after_fitting():
    # A product prior of 64 adds 16 pseudo-observations to each two-bit cell.
    p = np.array([[.5, .5, 0., 0., 0., 0.]])
    table = dep.predict(product(p), REFERENCE)
    np.testing.assert_allclose(table[0, :4], [.375, .125, .125, .375])
    assert not table[0, 4:].any()
    p = np.full((29, 6), .4)
    p[:, 0] = np.linspace(.01, .99, len(p))
    joint = dep.predict(product(p), REFERENCE)
    np.testing.assert_allclose(joint @ BITS, p, atol=1e-9, rtol=0.)
    # One row's stopping point is independent of slower or faster neighbors.
    np.testing.assert_allclose(joint[:1], dep.predict(product(p[:1]), REFERENCE), atol=1e-14, rtol=0.)
    # Conditional log odds are invariant to all fitted one-bit scalings, even
    # when conditioning on a state of the last four bits absent in references.
    for offset in range(0, 64, 4):
        a, b, c, d = np.log(joint[:, offset:offset+4]).T
        np.testing.assert_allclose(a+d-b-c, np.log(9), atol=1e-10)
    assert np.all(np.diff(joint[:, 3]) > 0) and np.all(np.diff(joint[:, 0]) < 0)


@pytest.mark.parametrize('codes', [np.tile(np.arange(64), 2), np.full(128, 13, dtype=np.uint64)])
def test_independent_limit(codes):
    p = np.random.default_rng(42).uniform(size=(21, 6))
    independent = product(p)
    np.testing.assert_allclose(dep.predict(independent, codes), independent, atol=1e-14)


def test_exact_support_and_extreme_probabilities():
    rng = np.random.default_rng(221)
    p = rng.choice([0., 1., 1e-14, 1.-1e-14, .2, .5, .7], size=(768, 6))
    p[:64] = BITS
    independent = product(p)
    saved = independent.copy()
    for codes in (np.repeat([0, 63], 64), np.repeat([0, 63], [127, 1]), REFERENCE):
        joint = dep.predict(independent, codes)
        assert joint.dtype == np.float64 and joint.shape == (768, 64)
        assert np.isfinite(joint).all() and joint.min() >= 0 and joint.max() <= 1
        np.testing.assert_array_equal(joint[:64], np.eye(64))
        np.testing.assert_array_equal(joint == 0., independent == 0.)
        np.testing.assert_allclose(joint.sum(1), 1, atol=1e-12)
        np.testing.assert_allclose(joint @ BITS, p, atol=1e-9, rtol=0.)
    np.testing.assert_array_equal(independent, saved)


def test_fallback_is_query_specific(monkeypatch):
    monkeypatch.setattr(dep, 'MAX_SWEEPS', 1)
    independent = product(np.array([[.5]*6, [.4, .7, .2, .6, .3, .4]]))
    joint = dep.predict(independent, REFERENCE)
    assert joint[0, 0] > independent[0, 0]
    np.testing.assert_allclose(joint[1], independent[1], atol=1e-14)


def test_invalid_inputs():
    independent = np.full((3, 64), 1/64)
    for invalid in [REFERENCE[:-1], REFERENCE[:, None], -REFERENCE, REFERENCE+64, REFERENCE.astype(float)]:
        with pytest.raises(ValueError):
            dep.predict(independent, invalid)
    for invalid in [independent[:, :-1], -independent, independent*0, independent*np.nan]:
        with pytest.raises(ValueError):
            dep.predict(invalid, REFERENCE)
