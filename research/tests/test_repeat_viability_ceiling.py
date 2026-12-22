import numpy as np
import pytest

from scripts.repeat_viability_ceiling import decide, mix


def test_overrides_ceiling_when_any_reading_exceeds_100():
    x = np.array([[[100, 95, 90], [110, 30, 20]], [[75, 50, 0], [100, 60, 30]], [[92, 75, 14], [90, 85, 10]]])
    np.testing.assert_array_equal(decide(x), [1., 0., .5])
    np.testing.assert_array_equal(decide(x, local=True)[0], [[1, 0, 0], [1, .5, .5], [1, .5, .5]])
    np.testing.assert_array_equal(decide(x[:, ::-1], local=True), decide(x, local=True).transpose(0, 2, 1))


def test_unbounded_excess_and_exact_local_selection():
    a, b = np.ones((3, 3, 3))*80., np.ones((3, 3, 3))*90.
    low, raw, projected = a-10., a+20., a-5.
    value = mix(a, b, raw, low, projected, np.array([1., 0., .5]))
    np.testing.assert_allclose(value[:, 0, 0], [100., 82.5, 91.25])
    np.testing.assert_array_equal(value, mix(a, b, raw, low, projected, np.broadcast_to(np.array([1.,0.,.5])[:, None, None], a.shape)))
    with pytest.raises(ValueError):
        mix(a, b, raw, low, projected, np.zeros((3, 3)))
    with pytest.raises(ValueError):
        decide(np.full((3,2,3), np.nan))
