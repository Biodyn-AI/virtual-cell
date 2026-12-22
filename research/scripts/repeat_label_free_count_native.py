"""Run published Cellpose weights, retaining counts, occupancy and native style embeddings."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def object_features(labels, style, model, diameter):
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.min() < 0:
        raise ValueError("Expected source-sized nonnegative instance labels")
    tag = f"{model}_d{diameter}"
    values = {
        f"native_count_{tag}": int(np.count_nonzero(np.unique(labels) > 0)),
        f"native_area_{tag}": float(np.mean(labels > 0)),
    }
    if diameter == 30:
        for i, v in enumerate(np.ravel(style)):
            # Native style is L2-normalized. Shifting gives a common nonnegative feature interface.
            values[f"style_{model}_{i}"] = float(1 + v)
    return values


def run(root, ids, device, which, diameters):
    import torch
    from cellpose import models

    torch.set_num_threads(1)
    model_list = {
        n: models.CellposeModel(
            gpu=device.startswith(("cuda", "mps")),
            device=torch.device(device),
            pretrained_model=str(root / "weights" / n),
        )
        for n in which
    }
    for key in ids:
        with np.load(root / "images" / (key + ".npz"), allow_pickle=False) as archive:
            image = archive["brightfield"]
        features = {}
        for label, model in model_list.items():
            for diameter in diameters:
                masks, _, style = model.eval(
                    image,
                    diameter=diameter,
                    channels=[0, 0],
                    normalize=True,
                    batch_size=4,
                )
                features.update(object_features(masks, style, label, diameter))
        print(
            json.dumps(
                {
                    "id": key,
                    "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                    "features": features,
                    "torch": torch.__version__,
                    "backend": device,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", required=True)
    p.add_argument("--weights", nargs="+", default=["cyto3", "livecell_cp3"])
    p.add_argument("--diameters", nargs="+", type=int, default=[15, 30, 45, 60])
    a = p.parse_args()
    run(
        a.root,
        [s.strip() for s in sys.stdin if s.strip()],
        a.device,
        a.weights,
        a.diameters,
    )
