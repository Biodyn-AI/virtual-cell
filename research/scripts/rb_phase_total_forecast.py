"""Forecast normalized total RB under sustained 1 µM palbociclib exposure."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rb_phase import pools
from rb_phase_min_drug import read_gz


def total_fold(hours, relative_kinase, cycling, lag):
    """Integrate stable synthesis and phase-dependent RB degradation from R(0)=1.

    Kinase entries apply to the interval beginning at that time. For a lagged
    transition, the midpoint activity averages preceding intervals, with a
    half-interval contribution from the current interval and untreated history.
    """
    hours = np.asarray(hours, dtype=float)
    relative_kinase = np.asarray(relative_kinase, dtype=float)
    step = hours[1] - hours[0]
    if (step <= 0 or hours[0] != 0 or not np.allclose(np.diff(hours),step) or lag < 0
            or not np.isclose(lag/step,round(lag/step)) or not 0 <= cycling <= 1
            or relative_kinase.shape != hours.shape or not np.isfinite(relative_kinase).all()):
        raise ValueError("Need a regular grid from zero, finite kinase, a fraction and a grid-aligned lag")
    levels = np.clip(relative_kinase, 0, 1)
    window = round(lag/step)
    if window:
        history = np.r_[np.ones(window), levels]
        weights = np.ones(window+1)
        weights[[0,-1]] = .5
        levels = np.convolve(history, weights/window, mode="valid")
    fast, slow = np.log(2)/np.array([6.4,37.3])
    synthesis = fast + cycling*(slow-fast)
    fold = np.ones_like(hours)
    for i,weight in enumerate(levels[:-1]):
        rate = fast + cycling*weight*(slow-fast)
        survival = np.exp(-rate*step)
        fold[i+1] = fold[i]*survival + synthesis/rate*(1-survival)
    return fold


def freeze(folder):
    dp = folder / "rb_phase_drug_original_CDK46i.json.gz"
    cp = folder / "rb_phase_miller_original.json.gz"
    wp = folder / "worster_prb_observations.json"
    exposure = read_gz(dp)
    control = read_gz(cp)["curves"]["control"]
    cycling = json.loads(wp.read_text())["percent_pRb_positive"]["insulin"][-1]/100
    hours = np.array(exposure["hours"])
    active = exposure["curves"]["primary"]
    at48 = hours.tolist().index(48)
    def kinase(row):
        return np.asarray(row["Md"]) + np.asarray(row["Mdp27"])
    ratio = exposure["retained_activity"]["primary"] * kinase(active)[:at48+1]/kinase(control)[:at48+1]
    sustained = np.r_[ratio, np.repeat(ratio[-1],len(hours)-len(ratio))]
    zero = np.zeros_like(hours)
    curves = {f"kinase_lag_{lag}h": total_fold(hours,sustained,cycling,lag) for lag in (0,6,12)}
    curves.update({f"hard_switch_lag_{lag}h":total_fold(hours,zero,cycling,lag) for lag in (0,6,12)})
    curves.update({"all_cycling_hard_switch":total_fold(hours,zero,1,0),"constant":np.ones_like(hours),
                   "Zhang_1b_prior_flat":np.where(hours==0,1,.31102148076747033),
                   "Zhang_1b_prior_geometric":.31102148076747033**(hours/48)})
    native = pools(active)["total"][:at48+1]/pools(control)["total"][:at48+1]
    return {"hours":hours.tolist(),"relative_kinase":sustained.tolist(),"cycling":cycling,
            "native_0_to_48":native.tolist(),"curves":{k:v.tolist() for k,v in curves.items()},
            "primary":"kinase_lag_12h","last_native_kinase_hour":48,
            "sources":{p.name:sha256(p.read_bytes()).hexdigest() for p in (dp,cp,wp,Path(__file__))}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.write_bytes(gzip.compress(json.dumps(freeze(args.folder),sort_keys=True,allow_nan=False).encode(),mtime=0))
