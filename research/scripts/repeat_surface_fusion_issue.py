"""Reforecast only the 27 opened development donors using weights from the other center."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_fusion import combine, design, project
from scripts.repeat_surface_fusion_cache import SITES
from scripts.repeat_surface_fusion_fit import donor_inputs
from scripts.repeat_surface_score import GRID, WIDTHS


def forecasts(root, sample, fit):
    complete = np.load(root/f"{sample}.npy", mmap_mode="r")
    for label, weights in fit["base"].items():
        yield label, project(combine(complete, np.array(weights)))
    cdf, x = donor_inputs(root, sample, fit["methods"])
    baseline, columns = design(cdf, x)
    for label, weights in fit["residual"].items():
        values = baseline.copy()
        for key, coefficient in weights.items():
            values += coefficient*columns[key]
        yield label, project(values)


def reforecast(root, subdir=""):
    output = root/subdir
    fits = json.loads((output/"fits.json").read_bytes())
    directory = output/"opposite_site"
    directory.mkdir(exist_ok=True)
    for site, source in zip(SITES, reversed(SITES)):
        with np.load(root/f"{site}.npz") as lab:
            samples = lab["donors"].tolist()
            assert fits[source]["methods"] == lab["names"].tolist()
        per_marker = []
        for sample in samples:
            names, cdf = zip(*forecasts(root, sample, fits[source]))
            estimates = np.stack(cdf).astype(np.float32)
            if not (np.isfinite(estimates).all() and (np.diff(estimates) >= 0).all()
                    and estimates.min() >= 0 and estimates.max() <= 1):
                raise ValueError(f"Invalid forecasts for {sample}")
            with np.load(root/f"{sample}.npz") as held:
                np.savez(directory/f"{sample}.npz", names=names, ids=held["ids"], source=source,
                         cdf=estimates)
                target = held["observed"][..., None] <= GRID[:-1]
                errors = np.subtract(estimates, target, dtype=float)
                per_marker.append((errors**2 @ WIDTHS).mean(1).T)
            print("Forecast", sample, flush=True)
        scores = np.mean(per_marker, axis=1)
        np.savez_compressed(output/f"{site}_fusion.npz", scores=scores, per_marker=per_marker,
                            source=source, donors=samples, names=names)
        print(site, dict(zip(names, scores.mean(0).round(7))), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    reforecast(cli.parse_args().root)
