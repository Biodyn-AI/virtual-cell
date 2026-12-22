from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared
from scripts.repeat_five_press import deleted, adapt, objective


def refit_each_row(shared, local, errors):
    """Literal augmented least squares with a separate intercept per person."""
    people, markers, n, k = shared.shape
    dtype = errors.dtype
    ids = torch.arange(people*n)
    indicator = torch.eye(people, dtype=dtype).repeat_interleave(n, 0)
    penalty = torch.eye(k*(people+1)+people, dtype=dtype)
    penalty[-people:] = 0.
    by_marker = []
    for j in range(markers):
        a = torch.cat((shared[:,j].reshape(-1,k), torch.block_diag(*local[:,j]), indicator), 1)
        y = errors[:,:,j].flatten()
        marker = []
        for i in ids:
            keep = ids != i
            design = a[keep]
            coef = torch.linalg.solve(design.T @ design+penalty, design.T @ y[keep])
            marker.append(y[i]-a[i] @ coef)
        by_marker.append(torch.stack(marker).reshape(people,n))
    return torch.stack(by_marker, 2)


def test_closed_form_deletions_and_gradients_equal_literal_refits():
    torch.manual_seed(4)
    raw = [torch.randn(*shape, dtype=torch.float64, requires_grad=True)
           for shape in [(3,2,6,3), (3,2,6,3), (3,6,2)]]
    centered = [t-t.mean(-2,keepdim=True) for t in raw]
    expected = refit_each_row(*raw)
    actual = deleted(*centered)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    grads = [torch.autograd.grad(x.square().mean(), raw) for x in (expected,actual)]
    for left,right in zip(*grads,strict=True):
        torch.testing.assert_close(left, right, rtol=0., atol=3e-12)


def test_rank_deficient_and_constant_groups():
    errors = torch.arange(12, dtype=torch.float64).reshape(2,3,2)
    errors -= errors.mean(1,keepdim=True)
    constant = torch.zeros((2,2,3,4),dtype=errors.dtype)
    torch.testing.assert_close(deleted(constant,constant,errors), errors*1.5)
    torch.testing.assert_close(deleted(constant,constant,errors,adjust=False), errors)


def packet():
    rng = np.random.default_rng(42)
    return rng.integers(0, 40, (9,128,5)), rng.integers(0, 30, (9,128,6))


def test_training_rejects_query_cells_and_unknown_control():
    x,y = packet()
    model = Shared(RankNet())
    with pytest.raises(ValueError):
        adapt(model, np.concatenate([x,x],axis=1), y, 'press', 37001, steps=4)
    with pytest.raises(ValueError):
        adapt(model, x, y, 'unknown', 37001, steps=4)


def test_deterministic_multistep_adaptation_without_mutating_prior():
    torch.manual_seed(41)
    model = Shared(RankNet())
    x,y = packet()
    before = deepcopy(model.state_dict())
    outputs = [adapt(model,x,y,mode,37001,steps=4,average_every=1)
               for mode in ('press','press','fitted','split','shuffled')]
    for name,value in before.items():
        torch.testing.assert_close(model.state_dict()[name], value, atol=0., rtol=0.)
        torch.testing.assert_close(outputs[0][name], outputs[1][name], atol=0., rtol=0.)
    for state in [before,*outputs[2:]]:
        assert any(not torch.equal(outputs[0][k], state[k]) for k in state)


def test_group_and_row_reordering_of_press():
    x,y = (torch.as_tensor(z, dtype=torch.float64) for z in packet())
    model = Shared(RankNet().double())
    left = objective(model, x, y, 'press')
    right = objective(model, x.flip((0,1)), y.flip((0,1)), 'press')
    torch.testing.assert_close(left, right, atol=1e-12, rtol=0.)
