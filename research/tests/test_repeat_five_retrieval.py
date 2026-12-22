"""Compare reference weighting with literal sums and test the information boundary."""
import math

import pytest
import torch

from scripts.repeat_five_cumulative import Cumulative
from scripts.repeat_five_ordinal import bins
from scripts.repeat_five_retrieval import Retrieval, estimate, starting_weights, distribution
from scripts.repeat_five_tilt import adapt, criterion
from scripts.repeat_surface_network import GRID


def inputs(n):
    torch.manual_seed(172)
    x = torch.randint(0, 7, (3, n+7, 5)).double()
    y = torch.randint(0, 11, (3, n, 6)).double()
    y[0, :, 3] = 0
    y[0, 0, 4] = 1000000
    return x, y


def test_tied_reference_counts_and_overflow():
    _, y = inputs(96)
    p = torch.randn(3, 7, 6, 16, dtype=y.dtype).softmax(-1)
    weights = starting_weights(p, bins(y)[0])
    torch.testing.assert_close(weights.sum(-1), torch.ones(3, 6, 7, dtype=y.dtype))
    shifted = torch.linspace(-1, 1, 96, dtype=y.dtype)
    posterior = (weights.log()+shifted).softmax(-1)
    values = distribution(posterior, y)
    for marker in (0, 3, 4):
        counts = y[0, :, marker].tolist()
        mass = []
        for i, count in enumerate(counts):
            left = sum(v<count for v in counts)
            right = sum(v<=count for v in counts)
            # Average all possible rank assignments for this tie, six cells per bin.
            expected = sum(float(p[0, 2, marker, j//6])/6 for j in range(left, right))/(right-left)
            assert float(weights[0, marker, 2, i]) == pytest.approx(expected, abs=1e-14)
            mass.append(expected*math.exp(float(shifted[i])))
        for t, edge in enumerate(GRID[:-1]):
            prior = (math.log1p(edge)+math.log1p(GRID[t+1]))/(2*math.log1p(GRID[-1]))
            observed = sum(w for w, v in zip(mass, counts) if v<=edge)/sum(mass)
            assert float(values[0, 2, marker, t]) == pytest.approx((96*observed+.25*prior)/96.25, abs=1e-14)


@pytest.mark.parametrize('n', [96,128])
def test_forward_replay_and_gradient(n):
    x, y = inputs(n)
    model = Retrieval().double()
    out, gap = estimate(model, list(x), y)
    assert gap < 1e-10
    predictions = model(x,y)
    for key, actual in zip(('joint','plain'), predictions):
        torch.testing.assert_close(actual, torch.stack([row[key] for row in out]))
    for row in out:
        assert set(row) == {'joint','plain','half','rotated','no_profile'}
        for v in row.values():
            assert v.min()>=0 and v.max()<=1 and v.diff(dim=-1).min()>=-1e-13
    for control in ('plain','rotated','no_profile','half'):
        assert (out[0][control]-out[0]['joint']).abs().max() > 1e-6
    criterion(predictions, y, y[:, :7]).backward()
    for layer in (model.query, model.key, model.maps):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.norm() > 0


def test_permutations_and_ragged_queries():
    x,y = inputs(128)
    model = Retrieval().double()
    original,_ = estimate(model, [x[0],x[1,:130],x[2]],y)
    cells = torch.randperm(128)
    people = [2,0,1]
    varied = [torch.cat((x[i,cells],x[i,128:130 if i==1 else None].flip(0))) for i in people]
    replay,_ = estimate(model, varied, y[people][:,cells])
    for i, j in enumerate(people):
        for k in ('joint','plain','half','no_profile'):
            torch.testing.assert_close(replay[i][k].flip(0), original[j][k], atol=1e-11, rtol=0)


def test_checkpoint_and_paired_only_adaptation():
    x,y = inputs(128)
    model = Retrieval()
    missing,extra = model.load_state_dict(Cumulative().state_dict(), strict=False)
    assert missing == ['query.weight','key.weight'] and not extra
    paired = x[:,:128].repeat(3,1,1)
    measured = y.repeat(3,1,1)
    state, trace = adapt(model, paired, measured, 47001, steps=2)
    assert len(trace) == 2 and not torch.equal(state['query.weight'],model.query.weight)
    with pytest.raises(ValueError):
        adapt(model, x.repeat(3,1,1), measured, 47001, steps=1)


def test_invalid_forecast_inputs():
    x,y = inputs(128)
    model = Retrieval().double()
    with pytest.raises(ValueError):
        estimate(model, list(x), y.float())
    with pytest.raises(ValueError):
        estimate(model, list(x)[:2], y)
    with pytest.raises(ValueError):
        model(x,y[:,:127])
