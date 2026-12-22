import numpy as np
import pytest
import torch

from scripts import repeat_five_grid as grid
from scripts.repeat_five_local_prototypes import adapt, fit_inputs, initial, loss, predict
from scripts.repeat_five_prototypes import Prototypes
from scripts.repeat_five_ordinal import bins
from scripts.repeat_five_smooth import split
from scripts.repeat_five_transfer_gate import _source


def sample():
    torch.manual_seed(553)
    return torch.randint(0, 7, (9, 128, 5)), torch.randint(0, 5, (9, 128, 6))


@pytest.mark.parametrize('excluded', [(0,), (3, 1)])
def test_fit_inputs_are_invariant_to_excluded_profiles(excluded):
    x, y = [z.double().numpy() for z in sample()]
    order = split(len(x))
    keep = fit_inputs(x, y, order, excluded)
    assert keep[1].shape == (9, 128-32*len(excluded), 6)
    for i in range(len(x)):
        omit = order[list(excluded), i].ravel()
        np.testing.assert_array_equal(keep[1][i], np.delete(y[i], omit, axis=0))
        x[i, omit] = y[i, omit] = np.nan
    for before, after in zip(keep, fit_inputs(x, y, order, excluded[::-1]), strict=True):
        np.testing.assert_array_equal(after, before)
    with pytest.raises(ValueError):
        fit_inputs(x, y, order, (0, 0))


@pytest.mark.parametrize('n', [48, 64, 96])
@torch.no_grad()
def test_original_rows_and_marginals(n):
    x, y = [z[:3].double() for z in sample()]
    y = y[:, :n]
    model = Prototypes().double()
    a, b, _, labels = initial(model, x, y)
    torch.testing.assert_close(labels, bins(y)[0])
    raw, features, direct, _ = _source(model, x, y)
    torch.testing.assert_close(4*torch.cat((a, b), 2), features)
    memberships, coords = model.components(features, y)
    expected = model.correct(raw, coords, memberships, direct, 'joint')[0]
    logits = predict(model, x, y)
    torch.testing.assert_close(logits, expected)
    target = torch.randint(0, 10, logits.shape[:-1])
    value, cdf = loss(logits, y, target)
    for p, measured, v in zip(logits.softmax(-1), y, cdf, strict=True):
        assert grid.overlap_check(p.numpy(), measured.numpy(), v.numpy()) < 1.e-10
    if n == 96:
        torch.testing.assert_close(value, grid.criterion(logits, y, target))


@pytest.mark.parametrize('n', [64, 96, 128])
def test_repeatable_update_and_original_128_cell_training(n):
    x, y = sample()
    base = Prototypes()
    saved = {k: v.clone() for k, v in base.state_dict().items()}
    kwargs = dict(seed=47001, steps=3)
    updated, trace = adapt(base, x[:, :n], y[:, :n], **kwargs)
    other = grid.adapt if n == 128 else adapt
    expected, replay = other(base, x[:, :n], y[:, :n], **kwargs)
    assert trace == replay and len({item[0] for item in trace}) == 3
    assert not torch.equal(saved['influence'], updated['influence'])
    for k, value in base.state_dict().items():
        assert torch.equal(value, saved[k]) and torch.equal(updated[k], expected[k])
        assert torch.isfinite(updated[k]).all()
