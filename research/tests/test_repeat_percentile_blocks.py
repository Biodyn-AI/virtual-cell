import numpy as np
import pytest

from scripts.repeat_percentile_blocks import partition
from scripts.repeat_percentile_learning import select


def panels():
    # Each row has a unique ID in column zero. The first key is deliberately last alphabetically.
    return {name: np.arange(size*13).reshape(size, 13)
            for name, size in [('z', 850), ('a', 256), ('c', 512), ('b', 511)]}


def test_original_blocks_first_and_exhaustive_disjoint_remainders():
    source = panels()
    mass = [.2, .5, .2, .1]
    x, y, weights, owners = partition(source, mass)
    assert x.shape == y.shape == (7, 256, 6)
    assert x.dtype == y.dtype == owners.dtype == np.int64 and weights.dtype == np.float64
    expected_x, expected_y = select(source)
    np.testing.assert_array_equal(x[:4], expected_x)
    np.testing.assert_array_equal(y[:4], expected_y)
    np.testing.assert_array_equal(owners, [0, 1, 2, 3, 0, 0, 2])
    np.testing.assert_allclose(np.bincount(owners, weights), mass)
    for i, cells in enumerate(source.values()):
        ids = x[owners == i, :, 0].ravel() // 13
        assert len(np.unique(ids)) == len(ids) == len(cells)//256 * 256
        remaining = np.setdiff1d(np.arange(len(cells)), ids[:256])
        extra = np.random.default_rng(22901+i).permutation(remaining)
        np.testing.assert_array_equal(ids[256:], extra[:len(ids)-256])
        np.testing.assert_array_equal(x[owners == i].reshape(-1, 6), cells[ids][:, [0, 1, 2, 3, 5, 6]])
        np.testing.assert_array_equal(y[owners == i].reshape(-1, 6), cells[ids, 7:])
        np.testing.assert_allclose(weights[owners == i], mass[i]/(len(cells)//256))
    for got, expected in zip(partition(source, mass), (x, y, weights, owners), strict=True):
        np.testing.assert_array_equal(got, expected)


def test_hidden_measurements_cannot_change_selection_or_visible_features():
    source = panels()
    mass = [.25]*4
    x, y, weights, owners = partition(source, mass)
    for cells in source.values():
        cells[:, 7:] += 300
        cells[:, 4] = 99999
    other_x, other_y, other_weights, other_owners = partition(source, mass)
    np.testing.assert_array_equal(other_x, x)
    np.testing.assert_array_equal(other_y, y + 300)
    np.testing.assert_array_equal(other_owners, owners)
    np.testing.assert_array_equal(other_weights, weights)


def test_identical_values_are_distinct_rows():
    x, y, weights, owners = partition({'one': np.zeros((768, 13), dtype=np.int16)}, [1.])
    assert x.shape == y.shape == (3, 256, 6) and not x.any() and not y.any()
    np.testing.assert_array_equal(owners, [0, 0, 0])
    np.testing.assert_allclose(weights, [1/3]*3)


@pytest.mark.parametrize('bad', [-1., .25, np.nan, np.inf, float(2**63)])
def test_reject_invalid_measurements_even_in_omitted_rows(bad):
    cells = np.zeros((257, 13))
    chosen = np.random.default_rng(22601).choice(257, 256, replace=False)
    omitted = np.setdiff1d(np.arange(257), chosen)
    cells[omitted, 12] = bad
    with pytest.raises(ValueError):
        partition({'one': cells}, [1.])


@pytest.mark.parametrize('shape', [(255, 13), (300, 12), (300, 14), (512,), (300, 13, 1)])
def test_invalid_shapes(shape):
    with pytest.raises(ValueError):
        partition({'one': np.ones(shape)}, [1.])


@pytest.mark.parametrize('mass', [[], [.5, .5], [.1]*4, [-.1, .2, .3, .6],
                                  [np.nan, 0., 0., 1.], [np.inf]*4, [[.25]]*4])
def test_invalid_participant_mass(mass):
    with pytest.raises(ValueError):
        partition(panels(), mass)
    with pytest.raises(ValueError):
        partition({}, [])
