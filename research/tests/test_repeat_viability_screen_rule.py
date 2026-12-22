"""Check inclusive fractions and a separate projection for the entire screen."""
import numpy as np
import pytest

from scripts.repeat_viability_screen_rule import classify, project, public


def test_cutoffs_and_order():
    x = np.full((50, 2, 3), 98.)
    assert classify(x) == .5
    x[0, 0] = 100.
    assert classify(x) == 0.
    x[-1, 0, 0] = 100.00001
    assert classify(x) == .5
    x[-1, 0] = 100.00001
    assert classify(x) == classify(x[::-1, ::-1]) == 1.
    assert classify(np.repeat(x, 2, axis=0)) == 1.


def test_shared_projection_and_public_mixture():
    raw = np.full((2, 3, 3), 110.)
    raw[0, 0, 0] = -1.
    for scope in (0., .5, 1.):
        bounded = project(raw, scope)
        assert bounded[0, 0, 0] == 0.
        assert bounded[1, 0, 1] == (100. if scope == 0. else 110.)
        model = public(*[np.full_like(raw, t) for t in (50., 70., 30., 10.)], scope)
        np.testing.assert_array_equal(model, (1.-scope)*65. + scope*20.)
    assert raw[0, 0, 0] == -1.


def test_reject_bad_arrays():
    for x in (np.ones((2, 3, 2)), np.full((1, 2, 3), np.nan), np.empty((0, 2, 3))):
        with pytest.raises(ValueError):
            classify(x)
    with pytest.raises(ValueError):
        project(np.ones((2, 3, 3)), .25)
    with pytest.raises(ValueError):
        public(np.ones((1, 3, 3)), *[np.ones((2, 3, 3))]*3, 1.)
