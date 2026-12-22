"""Run the original DIP and VUScope functions on prefix-only noisy cell trajectories."""

import argparse
import importlib.util
import warnings
from collections import defaultdict
from pathlib import Path
import numpy as np


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    inst = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inst)
    return inst


def run(root, clock):
    dip = module(root / "source/thunor_dip_a1e7e3f7.py", "published_dip")
    scope = module(root / "source/vuscope_utils.py", "published_vuscope")
    with np.load(root / f"prefix_{clock}.npz") as z:
        x = z["prefix"]
        t = np.linspace(0, clock, 9)
        doses = z["dose"]
        rate = np.array([24 * dip._expt_dip_inner(t, r)[0] for r in x])
        result = {"published_dip": rate}
        groups = defaultdict(list)
        for i, k in enumerate(zip(z["site"], z["plate"], z["line"], z["drug"])):
            groups[k].append(i)
        for mode in ["all", "four"]:
            anchored = rate.copy()
            ratio = rate.copy()
            fallback = 0
            for key, inds in groups.items():
                ids = np.array(inds)
                d = doses[ids]
                u = np.unique(d[d > 0])
                if len(u) < 3:
                    continue
                training_doses = u
                if mode == "four" and len(u) >= 6:
                    training_doses = u[
                        np.array([0, 2, 4, 5])
                        if len(u) == 6
                        else np.rint(np.linspace(0, len(u) - 1, 4)).astype(int)
                    ]
                take = np.isin(d, training_doses)
                ld = np.log10(d[take])
                lo = ld.min()
                hi = ld.max()
                if hi <= lo:
                    continue
                # Center separately on each physical well/column at 6 h as in the published workflow.
                offset = 0.1 if key[0] == "Meyer" else 1.0
                raw = np.maximum(2 ** x[ids] - offset, 0.0)
                anchor = np.array([np.interp(6, t, y) for y in raw])
                raw_norm = raw / np.maximum(anchor[:, None], 1e-8)
                times = t[t >= 6]
                tt = (times - 6) / 24
                vv = raw_norm[take][:, t >= 6]
                dd = np.broadcast_to(ld[:, None], vv.shape)
                time = np.broadcast_to(tt, vv.shape)
                valid = np.isfinite(vv) & (vv > 0) & (anchor[take, None] > 0)
                if valid.sum() < 12:
                    continue
                guesses = [
                    [1],
                    [100],
                    [0.1, 1, 10],
                    [lo, np.median(ld), hi],
                    [0.5],
                    [10],
                ]
                bounds = np.array(
                    [[0, 2], [0, np.inf], [0, np.inf], [lo, hi], [0, 2], [0, np.inf]]
                ).T
                with (
                    np.errstate(over="ignore", divide="ignore", invalid="ignore"),
                    warnings.catch_warnings(),
                ):
                    warnings.simplefilter("ignore")
                    scope.last_x = None
                    try:
                        par, _ = scope.fit_model(
                            scope.dose_time_response_model,
                            scope.residuals_dose_time_response_model,
                            guesses,
                            (dd[valid], time[valid]),
                            vv[valid],
                            bounds,
                            "mape",
                        )
                        pred = scope.dose_time_response_model(
                            par, (np.log10(d), (clock + 24 - 6) / 24)
                        )
                        at_issue = scope.dose_time_response_model(
                            par, (np.log10(d), (clock - 6) / 24)
                        )
                    except (ValueError, FloatingPointError, RuntimeError):
                        fallback += len(ids)
                        continue
                good = (
                    np.isfinite(pred)
                    & (pred > 0)
                    & np.isfinite(at_issue)
                    & (at_issue > 0)
                    & (anchor > 0)
                )
                anchored[ids[good]] = (
                    np.log2(anchor[good] * pred[good] + offset) - x[ids[good], -1]
                )
                ratio[ids[good]] = np.log2(
                    (anchor[good] * pred[good] + offset)
                    / (anchor[good] * at_issue[good] + offset)
                )
                fallback += int((~good).sum())
            result["vuscope_" + mode + "_observed_issue"] = anchored
            result["vuscope_" + mode + "_fitted_ratio"] = ratio
            print(mode, "fallback after fit", fallback, flush=True)
    np.savez_compressed(root / f"published_{clock}.npz", **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("clock", type=int)
    a = p.parse_args()
    run(a.root, a.clock)
