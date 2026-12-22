"""Evaluate transfers of a CDK2 reporter-state clock to separate physical well growth curves."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from fate_transfer_cdk2 import ARMS, digest, labels
from hms_vehicle_growth import euler_lotka
from lfct_growth_model import araujo_cycles
from lineage_clock import load, save


TARGETS = [18, 24, 36, 48]
COLORS = {"rgb(100%, 0%, 0%)": "ZD", "rgb(90.234375%, 62.304688%, 0%)": "MM"}
SVG_SHA = "9ae1975e8e7d5d40e4a7bb6a3902dfdb7d8e54646f41b00ac5e118ed21244650"


def ordinate(times, raw_y, at):
    # Read the two ordinate tokens around a requested clock. All later y values
    # remain untouched in the forecasting path, even when one SVG path spans 60 h.
    if at < times[0] or at > times[-1]:
        raise ValueError("No observed coordinates bracket the request")
    hi = int(np.searchsorted(times, at))
    if times[hi] == at:
        return float(raw_y[hi])
    lo = hi - 1
    return float(np.interp(at, times[lo:hi+1], list(map(float, raw_y[lo:hi+1]))))


def read_panel(svg, hours):
    if digest(svg) != SVG_SHA:
        raise ValueError("Unexpected vector figure")
    curves = {arm: [] for arm in ARMS}
    for node in ET.parse(svg).findall(".//{*}path"):
        arm = COLORS.get(node.get("stroke"))
        if arm is None or node.get("stroke-width") != "2.00866":
            continue
        tokens = node.get("d").split()
        if len(tokens) < 600 or set(tokens[::3]) - {"L","M"}:
            continue
        transform = np.fromstring(node.get("transform")[7:-1], sep=",")
        x = np.array(tokens[1::3], dtype=float)*transform[0]+transform[4]
        if not 322.6 < x[0] < 324.0 or np.any(np.diff(x) <= 0) or x[-1] < 460:
            continue
        # Published panel B tick centers: x=322.662 at 0 h, 464.355 at 60 h;
        # dots begin at the first 12-minute frame. y=182.940 is density 1.
        times = (x-322.662)*60/(464.355-322.662)
        values = []
        for h in hours:
            if h == 0:
                values.append(1.)  # author normalization to each well's initial count
            else:
                y = ordinate(times, tokens[2::3], h)*transform[3] + transform[5]
                values.append(float(1+(182.940-y)/10.5234))
        curves[arm].append(values)
    if any(len(wells) != 4 for wells in curves.values()):
        raise ValueError(f"Expected four continuous plotted wells per condition: {[len(v) for v in curves.values()]}")
    return curves


def integrated(distribution, matrix, weights, hours):
    weights = np.repeat(weights, 4)
    total = 0.
    for _ in range(hours):
        next_distribution = distribution @ matrix
        total += .5*((distribution + next_distribution) @ weights)
        distribution = next_distribution
    return float(total)


def freeze(early_path, state_path, clock_path):
    early, histories, calibrated = map(load, (early_path, state_path, clock_path))
    if calibrated["prefix_sha256"] != digest(state_path):
        raise ValueError("Inconsistent receiver calibration")
    stage_rate = euler_lotka(araujo_cycles())
    control = np.asarray(early["MM"])
    measured_control_rate = np.mean(np.log(control[:,1]/control[:,0]))/12
    fractions = {}
    origins = {}
    for arm, measurements in histories.items():
        states, ages = labels(np.asarray(measurements, dtype=float), 4)
        if states.shape != (321,20) or np.any(states[:,-1] < 0):
            raise ValueError("Complete, registered first-day reporter cohort required")
        origins[arm] = np.bincount(states[:,-1]*4+ages[:,-1], minlength=12)/len(states)
        valid = (states[:,8:20] >= 0).sum(0)
        if np.any(valid == 0):
            raise ValueError("No reporter measurements at a required early hour")
        fractions[arm] = np.column_stack([(states[:,8:20]==s).sum(0)/valid for s in range(3)])
    output = {}
    for arm in ARMS:
        own = np.array(early[arm])
        n0, n12 = own.T
        own_rates = np.log(n12/n0)/12
        other = np.array(early["MM" if arm=="ZD" else "ZD"])
        other_rate = np.median(np.log(other[:,1]/other[:,0]))/12
        matrix = np.asarray(calibrated["laws"][arm])
        methods = {}
        for end in TARGETS:
            lag = end - 12
            predictions = {"persistence":n12, "own_exponential":n12*np.exp(own_rates*lag),
                           "own_linear":np.maximum(.01,n12+(n12-n0)*lag/12),
                           "external_clock":n12*np.exp(stage_rate*lag),
                           "other_condition_early":n12*np.exp(other_rate*lag)}
            for state, weights in (("active",[0,1,1]),("half_intermediate",[0,.5,1]),("high",[0,0,1])):
                exposure = integrated(origins[arm],matrix,weights,lag)
                # Equal-duration hourly bins of the imaged control cover the
                # first 12 post-treatment hours at 0.2-hour sampling.
                control_fraction = float(np.mean(fractions["MM"]@weights))
                predictions["London_"+state] = n12*np.exp(stage_rate*exposure)
                predictions["control_"+state] = n12*np.exp(measured_control_rate*exposure/control_fraction)
            methods[str(end)] = {k:v.tolist() for k,v in predictions.items()}
        output[arm] = methods
    return {"sources":{p.name:digest(p) for p in (early_path,state_path,clock_path)},
            "model_sha256":digest(Path(__file__)), "target_hours":TARGETS, "arms":output}


def score(svg, early_path, lock, checksum):
    if digest(lock) != checksum:
        raise ValueError("Incorrect forecast hash")
    early, frozen = load(early_path), load(lock)
    if frozen["sources"][early_path.name] != digest(early_path):
        raise ValueError("Unexpected early count input")
    observed = read_panel(svg, TARGETS)
    evaluation = {}
    for arm, rows in frozen["arms"].items():
        other = "MM" if arm=="ZD" else "ZD"
        for i,hour in enumerate(TARGETS):
            truth = np.asarray(observed[arm])[:,i]
            proposals = rows[str(hour)].copy()
            donor_ratio = np.median(np.log(np.asarray(observed[other])[:,i] / np.array(early[other])[:,1]))
            proposals["other_condition_observed"] = (np.asarray(early[arm])[:,1]*np.exp(donor_ratio)).tolist()
            err = {k:float(np.mean(np.abs(np.log2(np.asarray(v)/truth)))) for k,v in proposals.items()}
            evaluation[f"{arm}/{hour}"] = {"observed":truth.tolist(), "predicted":proposals, "log2_mae":err}
    return {"forecast_sha256":checksum,"svg_sha256":digest(svg),"outcomes":evaluation}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prefix","freeze","score"))
    p.add_argument("output",type=Path)
    for name in ("svg","early","states","clock","locked"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--checksum")
    args=p.parse_args()
    if args.mode=="prefix":
        payload=read_panel(args.svg,[0,12])
    elif args.mode=="freeze":
        payload=freeze(args.early,args.states,args.clock)
    else:
        payload=score(args.svg,args.early,args.locked,args.checksum)
    save(args.output,payload)
    print(digest(args.output))
