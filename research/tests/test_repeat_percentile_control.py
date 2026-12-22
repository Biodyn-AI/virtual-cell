import numpy as np
import pytest
import torch

from scripts.repeat_percentile_control import channels, train
from scripts.repeat_percentile_diversity import train as previous


def test_controls_preserve_only_named_information():
    x = torch.tensor([[[8., 1., 1., 2., 4., 2.], [1., 0., 0., 0., 0., 17.]]])
    z = channels(x)
    torch.testing.assert_close(z['total'], torch.full_like(x, 3.))
    assert not torch.equal(z['sorted'][0, 0], z['sorted'][0, 1])
    for key in ('total', 'sorted'):
        assert torch.equal(z[key], channels(x.flip(2))[key])
    assert torch.equal(x, z['many_mix'])
    with pytest.raises(ValueError):
        channels(x[:, :, :-1])


def test_recover_same_measurement_schedule_and_weights():
    torch.set_num_threads(1)
    rng = np.random.default_rng(16)
    x, y = rng.poisson(3., (2, 4, 18, 6))
    args = x, y, np.array([.6,.4]), np.array([0,1,1,0]), 226031
    expected, usage = previous(*args, steps=12, batch=3)
    fitted, draws = train(*args, steps=12, batch=3)
    np.testing.assert_array_equal(draws, usage)
    for k, v in expected['many_mix'].items():
        assert torch.equal(fitted['many_mix'][k], v)
    assert not torch.equal(fitted['total']['start.weight'], fitted['sorted']['start.weight'])
