"""Distil a 128-reference training signal into matched 16-reference predictors."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch

from scripts import repeat_capture_learning as capture
from scripts import repeat_channel_learning as channel
from scripts.repeat_panel_holdout import digest
from scripts.repeat_population_learning import stratified
from scripts.repeat_sparse_evaluate import MODES, arrays
from scripts.repeat_surface_network import GRID, grid_cdf


ARMS = ('hard', 'soft')
NETS = tuple(mode + '_' + arm for arm in ARMS for mode in MODES)
INDIVIDUALS = [*NETS, *ARMS]


@torch.no_grad()
def lesson(cells, teacher):
    """Use the extra 112 paired rows only for supervision during training."""
    if cells.ndim != 3 or cells.shape[1:] != (256, 13):
        raise ValueError('Expected two blocks of 128 cells on the common panel')
    query = cells[:, 128:, :7].contiguous()
    hard = grid_cdf(cells[:, 128:, 7:])
    soft = .75 * teacher(cells[:, :128], query) + .25 * hard
    return cells[:, :16].contiguous(), query, dict(hard=hard, soft=soft)


def train(panels, mass, teacher, parent, mode, *, steps, batch):
    torch.manual_seed({'stable': 81497, 'spectrum': 91513}[mode])
    counts = torch.tensor(np.concatenate(list(panels.values())), dtype=torch.float32)
    sizes = torch.tensor(list(map(len, panels.values())))
    weights = torch.tensor(mass)
    membership = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    teacher.eval()
    branches = {}
    for key in ARMS:
        net = deepcopy(parent).train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=.000075)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000005)
        branches[key] = net, optimizer, schedule, torch.optim.swa_utils.AveragedModel(net)
    print(mode, len(panels), len(counts), steps, batch, flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step % 64 == 0:
            counts = counts[(membership.float() + .95 * torch.rand(len(counts))).argsort()]
        cells = capture.simulate(stratified(counts, sizes, weights, batch))['stress']
        ref, query, labels = lesson(channel.shifted(cells), teacher)
        losses = []
        for key, (net, optimizer, schedule, average) in branches.items():
            optimizer.zero_grad(set_to_none=True)
            estimate = net(ref, query)
            loss = ((estimate - labels[key]).square() * width).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step >= steps * 3 // 4 and ((step + 1) % 100 == 0 or step + 1 == steps):
                average.update_parameters(net)
            losses.append(round(float(loss.detach()), 6))
        if (step + 1) % 100 == 0 or step in (0, 19, steps - 1):
            print(step + 1, losses, round(time.monotonic() - start, 1), flush=True)
    return {key: branch[-1].module.state_dict() for key, branch in branches.items()}


def checkpoint(path):
    checksum = digest(path)
    if path.with_suffix('.sha256').read_text().split() != [checksum, path.name]:
        raise ValueError('Changed weights for ' + path.name)
    return torch.load(path, weights_only=True, map_location='cpu'), checksum


def load(folder):
    models, hashes = {}, {}
    for mode in MODES:
        path = folder / (mode + '_mentor.pt')
        states, hashes[path.name] = checkpoint(path)
        if set(states) != set(ARMS):
            raise ValueError('Unexpected student arms')
        for arm in ARMS:
            model = capture.network()
            model.load_state_dict(states[arm])
            models[mode + '_' + arm] = model.eval()
    return models, hashes


@torch.inference_mode()
def predict(models, sample):
    if set(sample) - {'x', 'y', 'query', 'ids', 'reference_ids'} or len(sample['query']) != 768:
        raise ValueError('Expected only paired inputs and 768 visible query rows')
    ref, query = arrays(sample, references=16)
    field = {key: models[key](ref, query)[0].numpy() for key in NETS}
    for arm in ARMS:
        field[arm] = (field['stable_' + arm] + field['spectrum_' + arm]) / 2
    return field


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history', type=Path)
    cli.add_argument('capture', type=Path)
    cli.add_argument('channel', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('mode', choices=MODES)
    args = cli.parse_args()
    torch.set_num_threads(1)
    destination = args.destination / (args.mode + '_mentor.pt')
    if destination.exists():
        raise FileExistsError(destination)
    teacher = channel.network()
    teacher.load_state_dict(checkpoint(args.channel / (args.mode + '_channel.pt'))[0]['shift'])
    model = capture.network()
    model.load_state_dict(checkpoint(args.capture / (args.mode + '_capture.pt'))[0]['stress'])
    panels, mass = capture.historical(args.history)
    state = train(panels, mass, teacher, model, args.mode, steps=3200, batch=4)
    with destination.open('xb') as f:
        torch.save(state, f)
    checksum = digest(destination) + '  ' + destination.name
    destination.with_suffix('.sha256').write_text(checksum + '\n')
    print(checksum, flush=True)
