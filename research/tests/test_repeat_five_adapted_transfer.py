"""Only synthetic cells and networks. Test full-reference transfer before issuance."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import repeat_five_adapted_transfer as trial
from scripts import repeat_five_prototype_transfer as parent
from scripts.repeat_five_local_prototypes import adapt
from scripts.repeat_five_prototypes import Prototypes


def fixture():
    torch.set_num_threads(1)
    torch.manual_seed(563)
    rng = np.random.default_rng(563)
    sources = [Prototypes().double().eval() for _ in range(2)]
    return sources, rng.integers(10, size=(9, 128, 5)), rng.integers(12, size=(9, 128, 6))


def test_full_reference_fits_match_553_and_leave_source_unchanged():
    sources, x, y = fixture()
    before = deepcopy(sources)
    states, traces = trial.fit(sources, x, y, steps=2)
    restored = trial.models(states)
    assert len(traces) == len(restored) == 2
    for i, seed in enumerate((47001, 47002)):
        expected, trace = adapt(before[i], torch.as_tensor(x), torch.as_tensor(y), seed, 2)
        assert trace == traces[i] and not restored[i].training
        for key, tensor in restored[i].state_dict().items():
            assert torch.equal(tensor, expected[key].double())
            assert torch.equal(sources[i].state_dict()[key], before[i].state_dict()[key])
        assert not torch.equal(restored[i].influence, sources[i].influence)
    queries = [x[i, :i+1] for i in range(len(x))]
    output = list(parent.forecast(restored, x, y, queries))
    assert [a.shape for a, _ in output] == [(6, i+1, 6, 16) for i in range(len(x))]
    assert max(gap for _, gap in output) < 1.e-9


def test_reject_concatenated_queries_partial_references_and_invalid_checkpoints():
    nets, x, y = fixture()
    bad = x.astype(float)
    bad[0, 0, 0] = np.nan
    for args in [(nets, bad, y), (nets, x[:, :96], y[:, :96]), (nets[:1], x, y),
                 (nets, -x, y), (nets, np.tile(x, (1, 2, 1)), y)]:
        with pytest.raises(ValueError):
            trial.fit(*args, steps=1)
    states = [net.float().state_dict() for net in nets]
    states[0]['influence'].fill_(torch.nan)
    with pytest.raises(ValueError):
        trial.models(states)


def test_outer_rows_and_coefficient_replay_must_be_exact():
    rng = np.random.default_rng(563)
    original = np.sort(rng.random((2, 4, 128, 6, 64)), axis=-1)
    fixed = original.copy()
    counts = rng.integers(12, size=(2, 128, 6))
    source, adapted = [np.sort(rng.random((2, 6, 128, 6, 64)), axis=-1) for _ in range(2)]
    previous, _ = parent.fit_modes(original, counts, source)
    expected, _ = parent.fit_modes(original, counts, adapted)
    fitted, gap = trial.calibrate(original, counts, source, previous, adapted)
    assert gap < 1.e-9 and set(expected) == set(fitted)
    np.testing.assert_array_equal(original, fixed)
    for k in expected:
        np.testing.assert_array_equal(fitted[k], expected[k])
    altered = deepcopy(previous)
    altered['joint_shared'][0, 0] = np.nextafter(altered['joint_shared'][0, 0], np.inf)
    with pytest.raises(ValueError):
        trial.calibrate(original, counts, source, altered, adapted)
    with pytest.raises(ValueError):
        trial.calibrate(original, counts, source, previous, adapted[:, :, :-1])


def test_mode_names_match_550_order_and_no_new_predictor_outputs():
    assert len(trial.METHODS) == 8 and trial.METHODS[-1] == 'adapted_joint'
    assert trial.METHODS == tuple(k.replace('prototype_', 'adapted_') for k in parent.METHODS)
