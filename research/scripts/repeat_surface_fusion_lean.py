"""Fit reduced surface-protein corrections on the previously opened donor cohorts."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_fusion import fit_residual
from scripts.repeat_surface_fusion_cache import SITES
from scripts.repeat_surface_fusion_issue import reforecast

REQUIRED = ("kumo", "multi", "marginal", "shift", "capture", "ridge_cdf_100", "ridge_normal_100")
CORE = ("kumo", "centered", "sharpness", "deviation", "asymmetry", "shrink", "resolution",
        "depth_contrast", "depth_sharpness", "marginal_bias", "disagreement_bias")
LINEAR = CORE + ("delta_ridge_cdf_100", "delta_ridge_normal_100")
COMPACT = LINEAR + ("delta_shift", "delta_capture")
PROPOSAL = "compact_0.001"


def reduced_fits(root):
    output = root/"lean"
    output.mkdir(exist_ok=True)
    stats = {}
    for site in SITES:
        with np.load(root/f"{site}_moments.npz") as moments, np.load(root/f"{site}.npz") as lab:
            np.testing.assert_equal(lab["donors"], moments["donors"])
            methods = lab["names"].tolist()
            keys = moments["columns"].tolist()
            stats[site] = moments["gram"].mean(0)
    stats["future"] = np.mean(list(stats.values()), axis=0)
    subsets = {
        "core": CORE, "linear": LINEAR, "compact": COMPACT,
        "plus_dpt": COMPACT+("delta_tabdpt",),
        "plus_transfer": COMPACT+("delta_tabdpt", "delta_transfer_tabicl"),
        "stable": [k for k in keys if k.startswith("delta_") or k in CORE],
    }
    fits = {}
    for source, gram in stats.items():
        corrections = {group+"_"+str(p): fit_residual(keys, gram, p, columns)
                       for group, columns in subsets.items() for p in (.0001, .001, .01)}
        fits[source] = dict(methods=methods, base={}, residual=corrections)
    future = dict(required=REQUIRED, proposal=PROPOSAL, weights=fits["future"]["residual"][PROPOSAL],
                  development_only=list(SITES), equal_site_weight=True)
    (output/"fits.json").write_text(json.dumps(fits, indent=2, allow_nan=False)+"\n")
    (output/"future.json").write_text(json.dumps(future, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    reduced_fits(root)
    reforecast(root, "lean")
