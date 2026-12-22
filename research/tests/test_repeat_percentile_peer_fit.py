import numpy as np
import torch

from scripts.repeat_percentile_diversity import train as previous
from scripts.repeat_percentile_peer_fit import train
from scripts.repeat_percentile_peer import Peer


def test_branches_share_the_original_draws_and_initialization():
    torch.set_num_threads(1)
    rng = np.random.default_rng(815)
    x, y = rng.poisson(2., (2, 5, 23, 6))
    args = x, y, np.array([.3, .7]), np.array([0, 1, 0, 0, 1]), 226031
    _, old_uses = previous(*args, steps=11, batch=3)
    fits, uses = train(*args, steps=11, batch=3)
    np.testing.assert_array_equal(old_uses, uses)
    replica, repeat_uses = train(*args, steps=11, batch=3)
    np.testing.assert_array_equal(repeat_uses, uses)
    assert set(fits) == {'peer', 'difference'}
    net = Peer()
    for arm, params in fits.items():
        net.load_state_dict(params)
        for k, value in params.items():
            assert torch.equal(replica[arm][k], value)
            assert torch.isfinite(value).all()
    assert any(not torch.equal(p, fits['difference'][k]) for k, p in fits['peer'].items())
