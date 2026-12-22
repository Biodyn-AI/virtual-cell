"""Learn how to reweight paired calibration cells to forecast seven withheld ADT distributions."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


GRID = np.unique(np.r_[np.arange(16), np.round(np.geomspace(16, 2048, 49))]).astype(int)


def grid_cdf(values):
    grid = torch.as_tensor(GRID[:-1], device=values.device)
    return (values.unsqueeze(-1) <= grid).float()


class ReferenceBlock(nn.Module):
    """Update each cell using only the labeled examples as keys and values."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, cells, n):
        b, m, d = cells.shape
        q, k, v = self.qkv(self.norm(cells)).view(b, m, 3, 4, d // 4).permute(2, 0, 3, 1, 4)
        update = F.scaled_dot_product_attention(q, k[:, :, :n], v[:, :, :n])
        cells = cells + self.mix(update.transpose(1, 2).reshape(b, m, d))
        return cells + self.ff(cells)


class SurfaceEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(55, 128)
        self.blocks = nn.ModuleList(ReferenceBlock(128) for _ in range(4))
        self.output = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 7 * 32))

    def forward(self, reference, query):
        n = reference.shape[1]
        logged = torch.log1p(reference)
        center = logged.mean(dim=1, keepdim=True)
        scale = logged.std(dim=1, keepdim=True).clamp_min(.23)
        inputs = torch.log1p(query)
        # Query target features are zeroed in both units. No other query can serve as a key.
        standardized = (inputs - center[:, :, :20]) / scale[:, :, :20]
        known = torch.cat((logged / 4, (logged - center) / scale), dim=-1)
        missing = torch.cat((F.pad(inputs / 4, (0, 7)), F.pad(standardized, (0, 7))), dim=-1)
        cells = self.project(torch.cat((F.pad(known, (0, 1), value=1), F.pad(missing, (0, 1))), dim=1))
        for layer in self.blocks:
            cells = layer(cells, n)
        codes = self.output(cells).reshape(len(cells), cells.shape[1], 7, 32).transpose(1, 2)
        keys = codes[:, :, :n, :16]
        queries = codes[:, :, n:, 16:]
        logits = torch.matmul(queries, keys.transpose(-2, -1)) / 4
        weights = logits.float().softmax(-1)
        evidence = grid_cdf(reference[:, :, 20:]).transpose(1, 2)
        with torch.autocast(device_type=reference.device.type, enabled=False):
            return torch.matmul(weights, evidence).transpose(1, 2).clamp(0, 1)


def sample_panel(table, starts, sizes, batch, mode):
    """Draw independent donor episodes with cell depth and marker-specific assay variation."""
    device = table.device
    donor = torch.randint(len(starts), (batch,), device=device)
    # A random cyclic traversal of a shuffled donor panel keeps the two sets disjoint.
    offset = (torch.rand(batch, 1, device=device) * sizes[donor, None]).long()
    rows = (offset + torch.arange(256, device=device)) % sizes[donor, None]
    counts = table[starts[donor, None] + rows]
    if mode == 'unshifted':
        return counts
    if mode == 'states':
        from scripts.repeat_surface_shift import sample_states
        return sample_states(counts)
    if mode == 'binding':
        from scripts.repeat_surface_capture import antibody_counts
        return antibody_counts(counts)
    if mode in ('capture', 'weighted', 'mixture'):
        from scripts.repeat_surface_capture import remeasure
        return remeasure(counts)
    # Change background and foreground independently, preserving the donor's cell states.
    def noise(m, d):
        return torch.randn(batch, m, d, device=device)

    baseline = counts.kthvalue(70, dim=1, keepdim=True).values
    excess = (torch.log1p(counts) - torch.log1p(baseline)).clamp(0, 4.5)
    level = (torch.log1p(baseline) + noise(1, 27) * 1.15 + noise(1, 1) * .75).clamp(.05, 5.5)
    contrast = (1.05 + .65 * noise(1, 27)).clamp(.05, 3.)
    positive = (level + contrast * excess).clamp_max(8).expm1()
    negative = level.expm1() * ((counts + .5) / (baseline + .5)).clamp_max(1)
    latent = torch.where(counts <= baseline, negative, positive)
    depth = (.25 * noise(256, 1) + .13 * noise(256, 27)).exp()
    shifted = torch.poisson(latent * depth)
    return torch.where(torch.rand(batch, 1, 1, device=device) < .1, counts, shifted)


def train(source, destination, steps, seed, mode):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    device = 'cuda'
    with np.load(source) as samples:
        historical = [samples[k] for k in sorted(samples.files) if k.split('_')[0] in
                      {'P1', 'P2', 'P3', 'P4', 'P5', 'P6'}]
    if mode in ('capture', 'weighted', 'mixture', 'binding'):
        from scripts.repeat_surface_capture import cell_signals, CaptureEstimator
        historical = [cell_signals(sample) for sample in historical]
    rng = np.random.default_rng(seed)
    for sample in historical:
        rng.shuffle(sample)
    table = torch.tensor(np.concatenate(historical), device=device, dtype=torch.float)
    sizes = torch.tensor([len(v) for v in historical], device=device)
    starts = sizes.cumsum(0) - sizes
    if mode in ('capture', 'mixture', 'binding'):
        model = CaptureEstimator(head='categorical' if mode == 'capture' else 'mixture')
    else:
        model = SurfaceEstimator()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.0005, total_steps=steps,
                                                    pct_start=.06)
    widths = torch.tensor(np.diff(np.log1p(GRID)), device=device, dtype=torch.float)
    for step in range(steps):
        panel = sample_panel(table, starts, sizes, 24, mode)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            estimate = model(panel[:, :128], panel[:, 128:, :20])
        truth = grid_cdf(panel[:, 128:, 20:])
        loss = ((estimate - truth).square() * widths).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        schedule.step()
        if step % 500 == 0:
            print(step, float(loss.detach()), flush=True)
    if not math.isfinite(loss.item()):
        raise RuntimeError('Nonfinite training loss')
    torch.save(model.state_dict(), destination)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('destination')
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--seed', type=int, default=1412)
    parser.add_argument('--mode', choices=['shift', 'unshifted', 'states', 'capture', 'weighted',
                                         'mixture', 'binding'],
                        default='shift')
    args = parser.parse_args()
    train(args.source, args.destination, args.steps, args.seed, args.mode)
