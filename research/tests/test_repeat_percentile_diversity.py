"""More distinct cells with fixed participant draws and fixed training budget."""
import numpy as np
import pytest
import torch

from scripts import repeat_percentile_diversity as larger
from scripts import repeat_percentile_range as previous


def test_block_draws_respect_participants():
    owners = np.array([0, 1, 2, 1, 1, 0])
    draws = np.tile([0, 1, 2], 1000)
    blocks = larger.Blocks(owners, 3, 17)
    chosen = blocks.draw(draws)
    np.testing.assert_array_equal(owners[chosen], draws)
    np.testing.assert_array_equal(chosen, larger.Blocks(owners, 3, 17).draw(draws))
    assert np.all(np.abs(np.bincount(chosen) - [500, 1000/3, 1000, 1000/3, 1000/3, 500]) < 65)
    np.testing.assert_array_equal(blocks.uses, np.bincount(chosen))


@pytest.mark.parametrize('bad', [[0, 1], [1, 0, 2], [0, 1, 2, 3], [0, 1, 2, -1], [0., 1., 2.]])
def test_bad_partition(bad):
    with pytest.raises(ValueError):
        larger.Blocks(np.array(bad), 3, 17)


def equal(a, b):
    return set(a) == set(b) and all(torch.equal(value, b[k]) for k, value in a.items())


def test_reproduction_and_treatment():
    torch.set_num_threads(1)
    x, y = np.random.default_rng(413).integers(0, 50, (2, 6, 32, 6))
    mass = [1/3]*3
    config = dict(seed=27, steps=7, batch=4)
    a, b = previous.train(x[:3], y[:3], mass, **config)
    small, uses = larger.train(x[:3], y[:3], mass, np.arange(3), **config)
    big, other = larger.train(x, y, mass, np.tile(np.arange(3), 2), **config)
    assert equal(a['direct'], big['direct']) and equal(b['direct'], big['broad_direct'])
    assert equal(small['direct'], small['many_direct'])
    assert equal(small['broad_direct'], small['many_broad'])
    assert equal(small['short_mix'], small['many_mix'])
    assert equal(small['short_mix'], big['short_mix'])
    assert not equal(big['short_mix'], big['many_mix'])
    assert not equal(big['many_mix'], big['many_direct'])
    assert not equal(big['many_mix'], big['many_broad'])
    assert 'many_ordinal' in big
    assert uses.sum() == other.sum() == 28
    np.testing.assert_array_equal(uses, other[:3]+other[3:])
