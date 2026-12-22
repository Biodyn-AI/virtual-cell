"""Learn from 128 reference cells per person using exact ridge deletion residuals."""
from copy import deepcopy

import numpy as np
import torch

from scripts.repeat_percentile_learning import ranks


ARMS = ('press', 'fitted', 'split', 'shuffled')


def deleted(shared, local, errors, *, adjust=True):
    """Fixed-design deleted residuals. Center each block and errors within person first."""
    y = errors.transpose(1, 2).unsqueeze(-1)
    eye = torch.eye(local.size(-1), dtype=local.dtype, device=local.device)
    transposed = local.transpose(-1, -2)
    # P sends any vector to its local-only ridge coefficients. The same
    # operator supplies the diagonal of the local smoother without forming it.
    p = torch.linalg.solve(transposed @ local + eye, transposed)
    a = shared-local @ (p @ shared)
    b = y-local @ (p @ y)
    system = eye+(shared.transpose(-1,-2) @ a).sum(0)
    rhs = (shared.transpose(-1,-2) @ b).sum(0)
    common = torch.linalg.solve(system, rhs)
    residual = (b-a @ common).squeeze(-1)
    if adjust:
        # The Schur complement adds A S^-1 A' to the local smoother.
        leverage = (local*p.transpose(-1,-2)).sum(-1) + 1/errors.size(1)
        dual = torch.linalg.solve(system, a.transpose(-1,-2))
        leverage = leverage+(a*dual.transpose(-1,-2)).sum(-1)
        if torch.any(leverage >= 1.):
            raise ArithmeticError('Unstable reference leverage')
        residual = residual/(1-leverage)
    return residual.transpose(1, 2)


def objective(model, x, y, arm, generator=None):
    if arm == 'split':
        order = torch.rand(len(x), 128, generator=generator).argsort(1)
        positions = torch.arange(len(x))[:, None], order
        values = y[positions]
        pred, _ = model(x[positions], values[:, :96])
        residual = pred-ranks(values[:, 96:])[0]
    else:
        blocks, error, _, _ = model.design(x, y)
        residual = deleted(*blocks, error, adjust=arm != 'fitted')
    return residual.square().mean()


def adapt(prior, x, y, arm, seed, *, steps=128, average_every=8):
    """Use only the original paired examples. Every arm draws the same people."""
    if (arm not in ARMS or len(x) < 8 or x.shape != (len(x),128,5)
            or y.shape != (len(x),128,6) or steps < 2*average_every or average_every < 1):
        raise ValueError('Require a registered arm and complete paired groups')
    if arm == 'shuffled':
        rng = np.random.default_rng(370)
        y = np.stack([rng.permutation(values) for values in y])
    visible, paired = (torch.as_tensor(z, dtype=torch.float32) for z in (x,y))
    model = deepcopy(prior).float().train()
    people = torch.Generator().manual_seed(seed)
    cells = torch.Generator().manual_seed(seed+100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4.e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=4.e-6)
    average = torch.optim.swa_utils.AveragedModel(model)
    for step in range(steps):
        ids = torch.randperm(len(x), generator=people)[:8]
        loss = objective(model, visible[ids], paired[ids], arm, cells)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step >= steps//2 and (step+1) % average_every == 0:
            average.update_parameters(model)
    return average.module.state_dict()
