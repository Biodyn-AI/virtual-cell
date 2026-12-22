"""Infer central viability only from a masked drug benchmark packet and official weights."""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from repeat_tabicl_regression import tabicl_predict


def infer(
    packet, weights, device, model=tabicl_predict, priors=("direct", "linear", "hill")
):
    names = []
    forecasts = []
    for prior in priors:
        train_prior = (
            np.zeros_like(packet["train_y"])
            if prior == "direct"
            else packet[f"train_{prior}"]
        )
        test_prior = (
            np.zeros(len(packet["test_X"]))
            if prior == "direct"
            else packet[f"test_{prior}"]
        )
        pred = model(
            packet["train_X"],
            packet["train_y"] - train_prior,
            packet["test_X"],
            weights,
            device,
            n_estimators=8,
        )
        for summary in ("mean", "median"):
            yhat = np.asarray(pred[summary], dtype=float) + test_prior
            if yhat.shape != (len(test_prior),) or not np.isfinite(yhat).all():
                raise ValueError("Pretrained model returned invalid query predictions")
            names.append(f"tabicl_{prior}_{summary}")
            forecasts.append(yhat)
    return {"names": np.array(names), "values": np.array(forecasts)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--weights", required=True)
    p.add_argument("--device", required=True)
    p.add_argument(
        "--prior", choices=["direct", "linear", "hill", "all"], default="all"
    )
    p.add_argument("--output", default="-")
    a = p.parse_args()
    with np.load(a.inputs, allow_pickle=False) as archive:
        preds = infer(
            archive,
            a.weights,
            a.device,
            priors=("direct", "linear", "hill") if a.prior == "all" else [a.prior],
        )
    if a.output == "-":
        buf = io.BytesIO()
        np.savez_compressed(buf, **preds)
        sys.stdout.buffer.write(buf.getvalue())
    else:
        np.savez_compressed(a.output, **preds)
