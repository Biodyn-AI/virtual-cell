"""Freeze pRb antibody projections for independent MCF10A growth-factor withdrawal and release."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from rb_phase import RB, exchange, percent, pools


def simulate_min():
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation
    from vhcell.preincubation import add_ligand_bolus
    cell, _, _, fingerprint = preparation(1.e-9, 1)
    idx = [cell.species.index(s) for s in RB]

    def feed(state):
        fresh = exchange(cell, state)
        fresh = add_ligand_bolus(cell.species, fresh, "E", 3.12)
        return add_ligand_bolus(cell.species, fresh, "INS", 10000 / 5.808)

    prepared = solve(cell, feed(cell.initial_state), [0, 2880.], 1.e-9).y[:, -1]
    first = np.arange(0., 48.5, .5)
    next_day = np.arange(0., 24.5, .5)
    curves = {}
    for group in ("withdrawal", "control"):
        start = exchange(cell, prepared) if group == "withdrawal" else feed(prepared)
        y = solve(cell, start, first * 60, 1.e-9).y
        ends = {group: y[:, -1], "release" if group == "withdrawal" else "refreshed_control": feed(y[:, -1])}
        for name, init in ends.items():
            ext = solve(cell, init, next_day * 60, 1.e-9).y
            curves[name] = dict(zip(RB, np.concatenate((y[idx], ext[idx, 1:]), axis=1).tolist()))
    return {"model_sha256": fingerprint, "hours": np.r_[first, 48 + next_day[1:]].tolist(), "curves": curves}


def read_native(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def freeze(folder):
    run = simulate_min()
    observations = json.loads((folder / "worster_prb_observations.json").read_text())["percent_pRb_positive"]
    low_path = folder / "rb_phase_fed_48_none.json.gz"
    low = read_native(low_path)
    ix = low["hours"].index(24.)
    calibration = {}
    for high_arm in ("none", "insulin"):
        upper_path = folder / f"rb_phase_fed_48_{high_arm}.json.gz"
        upper = read_native(upper_path)
        endpoints = [observations["none"][0], observations[high_arm][-1]]
        for projection in ("old_fraction", "S807_811", "S807_811_fraction", "S780", "total"):
            anchors = [pools(low["curves"]["0.0"])[projection][ix], pools(upper["curves"]["20.0"])[projection][ix]]
            calibration[f"{high_arm}_{projection}"] = {"model": anchors, "observed": endpoints}
    forecasts = {}
    for arm, red in run["curves"].items():
        forecasts[arm] = {}
        for hour in (24., 48., 72.):
            t = run["hours"].index(hour)
            vals = {k: float(v[t]) for k,v in pools(red).items()}
            out = {"molecular": vals}
            for high_arm in ("none","insulin"):
                for projection, link in (("S807_811","lognormal"), ("old_fraction","affine"),
                                         ("S807_811_fraction","lognormal"), ("S780","lognormal")):
                    cal = calibration[f"{high_arm}_{projection}"]
                    key = f"{high_arm}_{projection}_{link}"
                    out[key] = float(percent(vals[projection], cal["model"], cal["observed"], link))
                reference = [pools(run["curves"][other])["S807_811"][t] for other in ("withdrawal","control")]
                out[high_arm + "_clock_referenced"] = float(percent(vals["S807_811"], reference,
                                    calibration[high_arm + "_S807_811"]["observed"], "lognormal"))
            forecasts[arm][str(int(hour))] = out
    run.update(forecasts=forecasts, calibration=calibration, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_bytes(gzip.compress(json.dumps(freeze(args.folder), sort_keys=True, allow_nan=False).encode(), mtime=0))
