"""Small direct checks for 128-reference prototype transfer at unequal query lengths."""
import numpy as np
import pytest
import torch

from scripts import repeat_five_gating as gate
from scripts import repeat_five_prototype_transfer as trial
from scripts.repeat_five_grid import cdf
from scripts.repeat_five_prototypes import Prototypes


def fixture():
    torch.manual_seed(550)
    torch.set_num_threads(1)
    rng = np.random.default_rng(550)
    models = [Prototypes().double().eval() for _ in range(2)]
    x = rng.integers(10, size=(3, 128, 5))
    y = rng.integers(18, size=(3, 128, 6))
    y[:, :, 0] = 0
    y[0, :, 3] = 5000
    return models, x, y, rng.integers(9, size=(3, 7, 5))


def test_balanced_lengths_match_batched_study_545_for_every_mode():
    models, x, y, q = fixture()
    before = [[v.clone() for v in m.parameters()] for m in models]
    outcomes = torch.as_tensor(y).double()
    visible = torch.as_tensor(np.concatenate([x, q], axis=1)).double()
    a, b = [m.checked(visible, outcomes)[0] for m in models]
    direct = torch.stack([(a['joint'] if k == 'first' else .5*(a[k]+b[k])).softmax(-1)
                          for k in trial.MODES], 1)
    fits = list(trial.forecast(models, x, y, q))
    np.testing.assert_allclose(np.stack([v for v, _ in fits]), direct.numpy(), rtol=0., atol=1e-10)
    assert max(g for _, g in fits) < 1e-9
    for m, original in zip(models, before, strict=True):
        assert all(torch.equal(p, old) for p, old in zip(m.parameters(), original, strict=True))


def test_ragged_lengths_preserve_cell_and_person_order_and_cross_person_fit():
    models, x, y, q = fixture()
    queries = [q[0], q[1, :1], q[2, :4]]
    rows = list(trial.forecast(models, x, y, queries))
    assert [a.shape for a, _ in rows] == [(6, n, 6, 16) for n in (7, 1, 4)]
    reverse = [v[::-1].copy() for v in reversed(queries)]
    output = list(trial.forecast(models, x[::-1].copy(), y[::-1].copy(), reverse))
    for (a, _), (b, _) in zip(rows, reversed(output), strict=True):
        np.testing.assert_allclose(a, b[:, ::-1], atol=1e-10, rtol=0.)
    solo = next(trial.forecast(models, x[:1], y[:1], queries[:1]))[0]
    assert np.max(abs(rows[0][0]-solo)) > 1e-9
    bad_inputs = [(x[:, :-1],y,queries), (x,y[:, :-1],queries), (x,y,queries[:2]),
                  (x,y,[q[0],q[1],q[2,:0]]), (x,y,[q[0],q[1],-q[2]-1])]
    for args in bad_inputs:
        with pytest.raises(ValueError):
            next(trial.forecast(models, *args))


def test_mode_estimation_and_order_against_literal_541_replacements():
    rng = np.random.default_rng(11)
    original = np.sort(rng.random((2, 4, 128, 6, 64)), axis=-1)
    saved = original.copy()
    counts = rng.integers(8, size=(2, 128, 6))
    replacement = np.sort(rng.random((2, 6, 128, 6, 64)), axis=-1)
    coef, gap = trial.fit_modes(original, counts, replacement)
    assert gap < 1e-9
    np.testing.assert_array_equal(original, saved)
    p = rng.random((6, 10, 6, 16))
    p /= p.sum(-1, keepdims=True)
    rtn = original[0, 1:, :10]
    curves, error = trial.predict(p, counts[0], rtn, coef)
    assert error < 1.e-9 and gate.valid(curves)
    assert curves.shape == (8, 10, 6, 64)
    expected = {}
    for i, mode in enumerate(trial.MODES):
        sample = np.concatenate([replacement[:, i:i+1], original[:, 1:]], axis=1)
        fitted, _ = gate.fit(sample, counts)
        converted = cdf(torch.from_numpy(p[i:i+1]), torch.from_numpy(counts[:1]))[0].numpy()
        values = gate.issue(np.concatenate([converted[None], rtn]), fitted)
        expected['prototype_'+mode] = values[-1]
        if mode == 'joint':
            expected['prototype_marker'] = values[gate.METHODS.index('gating_marker')]
            expected['prototype_source'] = converted
    np.testing.assert_allclose(curves, np.stack([expected[k] for k in trial.METHODS]), atol=1e-12)
    with pytest.raises(ValueError):
        trial.fit_modes(original, counts, replacement[:, :, :-1])
    with pytest.raises(ValueError):
        trial.predict(p*2, counts[0], rtn, coef)
