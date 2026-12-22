"""Adapt laboratory weights using the visible distribution of the actual query cells."""
from copy import deepcopy

import numpy as np
import torch

from scripts.repeat_five_press import adapt as reference_only
from scripts.repeat_percentile_learning import ranks

ARMS = ('split','press','condition','rotated','background')


def draw(queries, ids, generator):
    return torch.stack([queries[i][torch.randperm(len(queries[i]),generator=generator)[:640]]
                        for i in ids.tolist()])


def loss(model, x, y, background):
    # The unlabeled cells affect the encoder's ranks and population summaries.
    # Recenter predictions on just the scored cells to cancel the final query mean.
    estimate, _ = model(torch.cat((x,background),dim=1), y[:,:96])
    scored = estimate[:,:32]
    error = scored-scored.mean(1,keepdim=True)+.5-ranks(y[:,96:])[0]
    return error.square().mean()


def adapt(prior, x, y, queries, arm, seed, *, steps=128, average_every=8):
    if (arm not in ARMS or len(x) < 8 or x.shape != (len(x),128,5)
            or y.shape != (len(x),128,6) or steps < 2*average_every or average_every < 1
            or len(queries)!=len(x) or any(q.shape!=(len(q),5) or len(q)<640 for q in queries)):
        raise ValueError('Require complete paired examples and 640 distinct query rows per person')
    if arm in ('press','split'):
        return reference_only(prior,x,y,arm,seed,steps=steps,average_every=average_every)
    if arm=='rotated':
        rng = np.random.default_rng(378)
        y = np.stack([rng.permutation(values) for values in y])
    visible, paired = (torch.as_tensor(z, dtype=torch.float32) for z in (x,y))
    bank = [torch.as_tensor(q,dtype=torch.float32) for q in queries]
    model = deepcopy(prior).float().train()
    people = torch.Generator().manual_seed(seed)
    cells = torch.Generator().manual_seed(seed+100)
    extra = torch.Generator().manual_seed(seed+200)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4.e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=4.e-6)
    average = torch.optim.swa_utils.AveragedModel(model)
    for step in range(steps):
        ids = torch.randperm(len(x),generator=people)[:8]
        order = torch.rand(len(ids),128,generator=cells).argsort(1)
        positions = ids[:,None],order
        objective = loss(model,visible[positions],paired[positions],draw(bank,ids,extra))
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step >= steps//2 and (step+1) % average_every == 0:
            average.update_parameters(model)
    return average.module.state_dict()
