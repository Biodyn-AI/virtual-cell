"""Hold out entire EU receiving replicate plates with the same drug roles and source inputs."""

import argparse
from pathlib import Path
import numpy as np


def separate(arrays, sites, stage):
    ids = arrays["ids"]
    anchor = arrays["anchor"]
    out = dict(arrays)
    for site in sites:
        fourth = arrays[f"batches{site}"] == "R4"
        if not fourth.any() or fourth.all():
            raise ValueError(f"Missing replicate assignments at {site}")
        # Keep the query's nuclei and positions only on the uncalibrated R4 plate;
        # every input from earlier technical plates belongs to the calibrators.
        allowed = (fourth[:, None] & ~anchor[None, :]) | (
            ~fourth[:, None] & anchor[None, :]
        )
        if stage == "truth":
            allowed = fourth[:, None] & ~anchor[None, :]
        for key in ["profile", "coords", "nuclei"]:
            name = f"{key}{site}"
            if name in out:
                out[name] = np.where(allowed[:, :, None], arrays[name], np.nan)
        if stage == "inputs" and np.isfinite(out[f"profile{site}"][fourth]).any():
            raise ValueError(f"Receiving body inputs on held replicate {site}")
        if len(allowed.T) != len(ids):
            raise ValueError("Chemical axes differ")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=["inputs", "truth"])
    a = p.parse_args()
    with np.load(a.folder / f"{a.stage}.npz") as source:
        out = separate(source, [22, 23, 24], a.stage)
    dest = a.folder.parent / "euopenscreen_plate"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / f"{a.stage}.npz", **out)
