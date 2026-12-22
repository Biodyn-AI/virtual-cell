"""Transfer locally adapted joint profiles with exact reference-calibration replay."""
import numpy as np
import torch

from scripts import repeat_five_prototype_transfer as parent
from scripts.repeat_five_local_prototypes import METHODS, adapt
from scripts.repeat_five_prototypes import Prototypes

SEEDS = (47001, 47002)
assert METHODS == tuple(k.replace('prototype_', 'adapted_') for k in parent.METHODS)


def fit(sources, x, y, steps=128):
    """Update each independent start on paired examples only. No query argument."""
    if (len(sources) != 2 or x.shape != (len(y), 128, 5) or y.shape != (len(x), 128, 6)
            or len(x) < 8 or any(not np.isfinite(a).all() or a.min() < 0 for a in (x, y))):
        raise ValueError('Require two starts and 128 paired examples per person')
    states, traces = [], []
    for net, seed in zip(sources, SEEDS, strict=True):
        state, trace = adapt(net, torch.as_tensor(x), torch.as_tensor(y), seed, steps)
        if len(set(k for k, _ in trace)) != steps or not np.isfinite([v for _, v in trace]).all():
            raise ArithmeticError('Invalid update transcript')
        states.append(state)
        traces.append(trace)
    return states, traces


def models(states):
    """Load the updated single-precision weights for double-precision inference."""
    if len(states) != 2:
        raise ValueError('Both updated checkpoints are required')
    loaded = []
    for state in states:
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise ValueError('Nonfinite checkpoint')
        network = Prototypes()
        network.load_state_dict(state, strict=True)
        loaded.append(network.eval().double())
    return loaded


def calibrate(original, counts, source, expected, adapted):
    """Reproduce every 550 scale and coefficient before replacing its outer folds."""
    restored, prior_gap = parent.fit_modes(original, counts, source)
    if set(expected) != set(restored) or any(
            not np.array_equal(expected[k], value) for k, value in restored.items()):
        raise ValueError('Study 550 coefficients do not match')
    fitted, gap = parent.fit_modes(original, counts, adapted)
    if not max(prior_gap, gap) < 1.e-9:
        raise ArithmeticError('Unverified coefficient solution')
    return fitted, max(prior_gap, gap)
