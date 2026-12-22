import numpy as np
import pytest

from scripts.repeat_ecar_oxygen import forecast


def test_switch_depends_only_on_sign_of_query_oxygen():
    measured = np.array([[-1., 3.], [2., -2.], [0., 0.], [0., 5.], [9., 7.]])
    core = np.arange(5.)
    local = core+8.
    pooled = core-4.
    out = forecast(measured, core, local, pooled)
    np.testing.assert_array_equal(out, core+[2., 2., -1., -1., -1.])
    np.testing.assert_array_equal(forecast(-abs(measured), core, local, pooled), core+[2., 2., -1., 2., 2.])


def test_shape_finite_and_permutation():
    rng = np.random.default_rng(16)
    oxygen = rng.normal(size=(11, 2))
    predictions = rng.normal(size=(3, 11))
    actual = forecast(oxygen, *predictions)
    check = forecast(oxygen[::-1], *predictions[:, ::-1])
    np.testing.assert_array_equal(actual, check[::-1])
    with pytest.raises(ValueError):
        forecast(oxygen[:-1], *predictions)
    with pytest.raises(ValueError):
        forecast(np.full_like(oxygen, np.nan), *predictions)
    with pytest.raises(ValueError):
        forecast(oxygen, *predictions[:, :, None])
