"""Direct published TabICL conditional-mean and conditional-median baselines for a held morphology panel."""

import argparse
from pathlib import Path
import sys
import numpy as np
from repeat_painting_nuclear_study import finite_mean
from repeat_tabicl_regression import tabicl_predict


def direct_shapes(z, donor, site, weights, device, predict=tabicl_predict):
    role = z["anchor"]
    measured = z[f"profile{site}"]
    if np.isfinite(measured[:, ~role]).any():
        raise ValueError("Held cell-body observation in training archive")
    recv = z[f"coords{site}"]
    xy = finite_mean(recv)
    donor_xy = np.nan_to_num(finite_mean(z[f"coords{donor}"]))
    values = np.c_[
        finite_mean(z[f"profile{donor}"]),
        finite_mean(z[f"nuclei{site}"]),
        xy,
        donor_xy,
        np.isfinite(recv).all(2).T.astype(float),
    ]
    y = finite_mean(measured)[:, :8]
    ok = np.isfinite(values).all(1)
    cal = role & ok & np.isfinite(y).all(1)
    held = ~role & ok
    labels = ["direct_mean", "direct_median"]
    forecast = np.empty((int(held.sum()), len(labels), 8))
    for j in range(8):
        if np.ptp(y[cal, j]) < 1e-8:
            forecast[:, :, j] = y[cal, j][0]
        else:
            pred = predict(
                values[cal],
                y[cal, j],
                values[held],
                weights,
                device,
                query_batch_size=256,
            )
            for i, k in enumerate(("mean", "median")):
                forecast[:, i, j] = pred[k]
        print("completed feature", j, file=sys.stderr, flush=True)
    if not np.isfinite(forecast).all():
        raise ValueError("Nonfinite foundation predictions")
    return {
        f"ids{site}": z["ids"][held],
        f"anchors{site}": z["ids"][cal],
        f"labels{site}": np.array(labels),
        f"values{site}": forecast.astype("f4"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--site", type=int, required=True)
    p.add_argument("--donor", type=int, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    with np.load(a.inputs) as z:
        np.savez_compressed(
            sys.stdout.buffer, **direct_shapes(z, a.donor, a.site, a.weights, a.device)
        )
