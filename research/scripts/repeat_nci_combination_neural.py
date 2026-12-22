"""Neural correction with agent-exchange symmetry and a learned choice of growth reference."""
import argparse
from pathlib import Path
import numpy as np


def exchange_order(features):
    swapped = {"a": "b", "b": "a"}
    names = ["_".join(swapped.get(token, token) for token in key.split("_")) for key in features]
    return [features.index(name) for name in names]


def train(packet, mode, seed, device):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    names = packet["features"].tolist()
    references = ["physical", "activity_growth", "minimum", "nci", "unweighted", "pair_growth"]
    columns = [names.index(name) for name in references]
    order = exchange_order(names)
    x = torch.tensor(packet["x"], dtype=torch.float32, device=device)
    q = torch.tensor(packet["q"], dtype=torch.float32, device=device)
    y = torch.tensor(packet["y"], dtype=torch.float32, device=device)
    stacked = torch.cat([x, x[:, order]])
    center = stacked.mean(0)
    scale = stacked.std(0).clamp_min(.01)

    def inputs(raw):
        normalized = ((raw-center)/scale).clamp(-8, 8)
        return torch.cat([normalized, normalized[:, order]], dim=0)

    width = 128
    output = 1+len(columns) if mode == "adaptive" else 1
    model = nn.Sequential(
        nn.Linear(x.shape[1], width), nn.SiLU(),
        nn.Linear(width, width), nn.SiLU(), nn.Dropout(.10),
        nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, output),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.003)
    batch = 2048
    epochs = 34
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00012)

    def predict(values):
        raw = model(inputs(values))
        first, second = raw.chunk(2)
        symmetric = (first+second)/2
        if mode == "direct":
            return 80. + 30.*symmetric[:,0]
        if mode == "adaptive":
            weights = torch.softmax(symmetric[:,1:], dim=1)
            offset = torch.sum(weights * values[:,columns], dim=1)
        else:
            offset = values[:, names.index(mode)]
        return offset + 10.*symmetric[:,0]

    for _ in range(epochs):
        model.train()
        for indices in torch.randperm(len(x), device=device).split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(predict(x[indices]), y[indices], beta=1.)
            loss.backward()
            optimizer.step()
        schedule.step()
    model.eval()
    with torch.inference_mode():
        return predict(q).cpu().numpy()


def issue(root, site, device):
    import torch
    torch.set_num_threads(2)
    folder = root/"neural"
    folder.mkdir(exist_ok=True)
    with np.load(root/f"{site}_inputs.npz") as bank:
        packet = dict(bank)
    for mode in ("adaptive", "physical", "direct", "nci", "activity_growth"):
        path = folder / f"{site}_{mode}.npz"
        if path.exists():
            continue
        forecasts = np.array([train(packet, mode, seed, device) for seed in range(21, 26)])
        if not np.isfinite(forecasts).all():
            raise ValueError(f"{mode} has nonfinite outputs")
        np.savez_compressed(path, ids=packet["ids"], predictions=forecasts)
        print(site, mode, forecasts.shape, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    for study in ("FF","FG"):
        issue(args.folder, study, args.device)
