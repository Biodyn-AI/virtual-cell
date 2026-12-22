"""Predict six within-person marker percentiles from one specimen's visible counts."""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn


INPUTS = ("CD3", "CD25", "CD27", "CD45RO", "CD127", "CD279")
TARGETS = ("CD4", "CD8", "CD14", "CD19", "CD56", "CD45RA")
CHECKPOINTS = ("diverse_226031.pt", "diverse_226057.pt")


class _Direct(nn.Module):
    """Direct branch of repeat_percentile_learning.Network, without training dependencies."""

    def __init__(self):
        super().__init__()
        self.start = nn.Linear(54, 96)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 128), nn.GELU(), nn.Linear(128, 96))
            for _ in range(3))
        self.pool = nn.Linear(192, 96)
        self.end = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 6))

    def forward(self, x):
        # Ranks and tie sizes are relative to all cells in this one specimen.
        columns = x.transpose(1, 2).contiguous()
        ordered = columns.sort(-1).values
        left = torch.searchsorted(ordered, columns)
        right = torch.searchsorted(ordered, columns, right=True)
        mid = ((left + right) / (2*x.size(1))).transpose(1, 2)
        tie = ((right - left) / x.size(1)).transpose(1, 2)
        log = x.log1p()
        mean = log.mean(1, keepdim=True)
        sd = log.std(1, keepdim=True).clamp_min(.15)
        shifted = log - mean
        centered = shifted - shifted.mean(2, keepdim=True)
        fraction = (x > 0).float().mean(1, keepdim=True)
        h = self.start(torch.cat((log / 4, shifted, shifted / sd, centered, mid*2-1, tie,
                                  mean.expand_as(x)/4, sd.expand_as(x), fraction.expand_as(x)), 2))
        h = h + self.blocks[0](h)
        summary = torch.cat((h.mean(1, keepdim=True), h.std(1, keepdim=True)), 2)
        h = h + self.pool(summary)
        for block in self.blocks[1:]:
            h = h + block(h)
        p = self.end(h).sigmoid()
        return (p - p.mean(1, keepdim=True) + .5).clamp(0, 1)


def load(path):
    """Load both many_mix state dictionaries on CPU after checking SHA-256 sidecars."""
    models = []
    for name in CHECKPOINTS:
        checkpoint = Path(path) / name
        payload = checkpoint.read_bytes()
        receipt = checkpoint.with_suffix(".sha256").read_text().split()
        if not receipt or receipt[0] != hashlib.sha256(payload).hexdigest():
            raise ValueError(f"Different checkpoint SHA-256 for {name}")
        states = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if "many_mix" not in states:
            raise ValueError(f"Missing many_mix weights in {name}")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = _Direct().float()
        model.load_state_dict(states["many_mix"], strict=True)
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError(f"Nonfinite weights in {name}")
        models.append(model.eval())
    return tuple(models)


@torch.inference_mode()
def predict(models, counts):
    """Return n × 6 float64 predictions in TARGETS order. Supply one person in INPUTS order."""
    x = np.asarray(counts)
    if (x.ndim != 2 or x.shape[1] != 6 or len(x) < 2 or x.dtype.kind not in "ui"
            or x.min() < 0 or not x.any(axis=1).all()):
        raise ValueError("Require at least two cells with six nonnegative integer counts "
                         "and at least one visible count per cell")
    if len(models) != 2:
        raise ValueError("Both many_mix models are required")
    # Retain row- or column-major layout for the original reduction order.
    if any(stride < 0 for stride in x.strides):
        x = x.copy()
    cells = torch.tensor(x, dtype=torch.float32, device="cpu")[None]
    return torch.stack([model(cells)[0] for model in models]).double().mean(0).numpy()


def run(weights, source, output):
    """Read counts and markers from NPZ. Carry optional unique cell IDs through in order."""
    if output.exists():
        raise FileExistsError(output)
    with np.load(source, allow_pickle=False) as sample:
        if ("counts" not in sample or "markers" not in sample
                or sample["markers"].tolist() != list(INPUTS)):
            raise ValueError(f"Expected counts and markers in order {INPUTS}")
        counts = sample["counts"]
        extra = {}
        if "ids" in sample:
            ids = sample["ids"]
            if (ids.shape != counts.shape[:1] or ids.ndim != 1 or ids.dtype.kind not in "iuUS"
                    or len(np.unique(ids)) != len(ids)):
                raise ValueError("Expected one unique integer or string ID per cell")
            extra["ids"] = ids
    predictions = predict(load(weights), counts)
    with output.open("xb") as stream:
        np.savez_compressed(stream, predictions=predictions, markers=TARGETS, **extra)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path, help="directory with the two checkpoint and SHA-256 pairs")
    cli.add_argument("source", type=Path, help=f"NPZ with counts, markers {INPUTS} and optional ids")
    cli.add_argument("output", type=Path, help="new NPZ with predictions, markers and optional ids")
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.weights, args.source, args.output)
