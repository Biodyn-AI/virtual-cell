import numpy as np
import pytest
from scipy.stats import rankdata

from scripts.repeat_live_relative import image_ranks, shrink


@pytest.mark.parametrize('width', [30, 40])
def test_unordered_fields_ties_singletons_and_future_invariance(width):
    rng = np.random.default_rng(width)
    x = rng.integers(8, size=(43, width)).astype(np.float32)
    field = rng.integers(3, size=len(x))
    field[8] = 8
    rank, rotated = image_ranks(x, field)
    assert rank.shape == rotated.shape == (43, width-10)
    for t, f in set(zip(x[:, 0], field)):
        rows = (x[:, 0] == t) & (field == f)
        raw = x[rows][:, [1, *range(11, width)]]
        direct = (rankdata(raw, axis=0)-.5)/len(raw)
        np.testing.assert_allclose(rank[rows], direct, atol=1e-7)
        np.testing.assert_array_equal(rotated[rows], np.roll(rank[rows], 1, axis=0))
    earlier = x[:, 0] <= 4
    np.testing.assert_array_equal(image_ranks(x[earlier], field[earlier])[0], rank[earlier])
    x[~earlier, 1:] += 30
    np.testing.assert_array_equal(image_ranks(x, field)[0][earlier], rank[earlier])


def test_pilot_count_alone_controls_shrinkage():
    p = np.array([0., .3, 1.])
    q = np.array([.4, .1, .6])
    np.testing.assert_allclose(shrink(p, q, 650), (p+q)/2)
    np.testing.assert_allclose(shrink(p, q, 0), q)
    with pytest.raises(ValueError):
        shrink(p, q, -1)
    with pytest.raises(ValueError):
        image_ranks(np.ones((4, 29)), np.ones(4))
