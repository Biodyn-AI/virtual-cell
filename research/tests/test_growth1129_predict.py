"""Public margin calculator applies the saved, exchangeable 96-hour fit."""

import numpy as np
import pytest

from scripts import growth1129_predict as predict


def test_exchangeable_outputs():
    x, y = [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0, 4.0]
    a, b = [100.0, 98.0, 85.0, 60.0], [100.0, 92.0, 44.0, 20.0, 10.0]
    one = predict.estimate(x, y, a, b)
    two = predict.estimate(y, x, b, a)
    for name in one:
        np.testing.assert_allclose(one[name], two[name].T)
    np.testing.assert_array_equal(one["bliss"], np.outer(a[1:], b[1:]) / 100)
    np.testing.assert_allclose(one["blend"], (one["bliss"] + one["correction"]) / 2)


def test_refuses_fractional_origin():
    with pytest.raises(ValueError):
        predict.estimate(*[[0, 1, 2, 3]] * 2, *[[1, 0.9, 0.8, 0.7]] * 2)
