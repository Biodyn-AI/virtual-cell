"""Transfer the longitudinal mammary-cluster EGF exposure response to new acquisitions."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def mean_exposure(dose, hour, lag, density, depleted, restart=0):
    """Estimate effective EGF per cell at the specified pre-assay lag."""
    if dose == 0:
        return 0.
    at = max(0., hour - lag)
    elapsed = at - restart if at >= restart else at
    doses = sorted(map(float, depleted))
    fraction = [np.interp(elapsed, [0, 24, 48, 72], np.log(depleted[str(d)])) for d in doses]
    return dose * np.exp(np.interp(np.log(dose), np.log(doses), fraction)) / density


def run(source):
    longitudinal = json.loads(gzip.decompress(source.read_bytes()))
    observed = longitudinal["observed_pct"]
    depleted = longitudinal["measured_relative_EGF"]
    sites = ["peripheral", "interior"]
    doses = sorted(map(float, observed))
    times = [24, 48, 72]
    rows = [(d, i, t, observed[str(d)][s][j])
            for d in doses for i, s in enumerate(sites) for j, t in enumerate(times)]
    dot = lambda x: ".".join(x)
    keys = [("dense_24h", 24, 2, 0), ("control_IgG_48h", 48, 1, 0),
            ("replace_48h", 48, 1, 24), ("untreated_48h", 48, 1, 0)]
    # Include all visibly plausible dose labels before opening the new assay.
    grid = np.array([0., .0001, .0003, .001, .003, .01, .03, .05, .1, .2, .3, .5, 1., 2., 3., 5., 10., 20., 30., 50., 100.])
    predictions = {k: {} for k, _, _, _ in keys}
    fits = {}
    for lag in [0, 20]:
        exposure = np.array([mean_exposure(d, t, lag, 1, depleted) for d, _, t, _ in rows])
        sites_ix = np.array([i for _, i, _, _ in rows])
        y = np.array([v for _, _, _, v in rows])
        for shared, free_hill in [(False, False), (True, False), (False, True)]:
            def hill(c, s, p):
                ec50 = np.exp(np.where(s == 0, p[1], p[1] if shared else p[2]))
                power = p[-1] if free_hill else 1.
                return p[0] * np.power(c, power) / (np.power(c, power) + np.power(ec50, power))
            start = [45, -5] + ([] if shared else [-4]) + ([1.] if free_hill else [])
            lower = [1, -20] + ([] if shared else [-20]) + ([.25] if free_hill else [])
            upper = [100, 4] + ([] if shared else [4]) + ([5.] if free_hill else [])
            p = least_squares(lambda pars: hill(exposure, sites_ix, pars)-y, start, bounds=(lower, upper)).x
            name = dot(["Hill", str(lag), "shared" if shared else "spatial", "free" if free_hill else "unit"])
            fits[name] = p.tolist()
            for kind, hour, density, restart in keys:
                for amount in ["per_cell", "nominal"]:
                    x = np.array([mean_exposure(d, hour, lag, density if amount == "per_cell" else 1, depleted, restart) for d in grid])
                    predictions[kind][name+"."+amount] = [hill(x, i, p).tolist() for i in range(2)]
    for kind, hour, density, restart in keys:
        out = predictions[kind]
        for i, site in enumerate(sites):
            for target in ["24", "elapsed", "chronological", "all"]:
                j = {"24": 0, "elapsed": times.index(hour-restart), "chronological": times.index(hour), "all": None}[target]
                for pooled in (True, False):
                    indexing = sites if pooled else [site]
                    v = [np.mean([observed[str(d)][s] if j is None else observed[str(d)][s][j] for s in indexing]) for d in doses]
                    for metric in ["linear", "log"]:
                        for amount in ["per_cell", "nominal"]:
                            floor = .0001 if metric == "log" else 0.
                            xp = np.r_[floor, doses]
                            x = grid / (density if amount == "per_cell" else 1)
                            if metric == "log":
                                xp, x = np.log(xp), np.log(np.maximum(x, floor))
                            curve = np.interp(x, xp, np.r_[0., v]).tolist()
                            name = dot(["donor", target, "pooled" if pooled else "spatial", metric, amount])
                            out.setdefault(name, [None, None])[i] = curve
            for name, val in [("carry_all", np.mean([v for *_, v in rows])),
                              ("zero", 0.), ("Koberlin_20h", 25.75)]:
                out.setdefault(name, [None, None])[i] = np.full(len(grid), val).tolist()
    return {"calibration_sha256": sha256(source.read_bytes()).hexdigest(), "model_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "hours_in_lagged_Hill_primary": 20, "primary": "Hill.20.spatial.unit.per_cell", "sites": sites, "dose_grid": grid.tolist(),
            "parameters": fits, "forecast": predictions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("longitudinal", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(gzip.compress(json.dumps(run(args.longitudinal), sort_keys=True, allow_nan=False).encode(), mtime=0))
