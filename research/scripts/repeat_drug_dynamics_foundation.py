"""Estimate direct and growth-rate residual forecasts using the same balanced calibration rows."""

import argparse
from pathlib import Path
import numpy as np
from repeat_drug_aml_public import public_predictions


def run(root, clock, engine, weights):
    inp = root / f"found_inputs_{clock}.npz"
    out = {}
    with np.load(inp) as z:
        x, y, q = z["train_X"], z["train_y"], z["test_X"]
        old, now = z["train_prior"], z["test_prior"]
    for residual in (False, True):
        kind = "residual" if residual else "direct"
        path = root / f"{engine}_{kind}_inputs_{clock}.npz"
        target = root / f"{engine}_{kind}_values_{clock}.npz"
        np.savez_compressed(
            path, train_X=x, train_y=y - old if residual else y, test_X=q
        )
        public_predictions(path, target, engine, weights)
        with np.load(target) as bank:
            for k in bank.files:
                out[f"{engine}_{kind}_{k}"] = bank[k] + (now if residual else 0)
    np.savez_compressed(root / f"{engine}_{clock}.npz", **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("clock", type=int)
    p.add_argument("engine")
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    run(a.root, a.clock, a.engine, a.weights)
