"""Test fixed recovery clocks on separately measured zinc-resupply population counts."""
import argparse
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np

from fate_transfer_cdk2 import digest, labels, read_lo
from fate_transfer_counts import SVG_SHA, ordinate
from lineage_clock import load, save


# One dashed outline ends at 59.34 h. Use the last common complete hour.
TARGETS = (30, 36, 48, 59)
COLORS = {"rgb(90.234375%, 62.304688%, 0%)": "MM", "rgb(0%, 0%, 100%)": "ZR"}
DELAYS = {"instant":0., "eight_hour_delay":8., "S_G2_M_delay":16.29, "full_cycle_delay":20.33}
MIX_DELAYS = (24.29, 8.97/2 + 6.52 + .8, 0.)
X0, X60 = 322.662, 464.355


def dashed_center(path, x):
    # The publisher outlined every dash as a filled polygon. Read y only in
    # polygons needed at this x; interpolate the narrow blank between dashes.
    edges = []
    for chunk in re.findall(r"M ([^M]+?) Z(?: |$)", path):
        coords = chunk.replace("L ", "").split()
        xs = np.array(coords[::2], dtype=float)
        if len(xs) < 3 or xs.min() == xs.max():
            continue
        edges.append((float(xs.min()), float(xs.max()), xs, coords[1::2]))

    def center(edge, at):
        left, right, xs, raw_y = edge
        at = np.clip(at, left+1.e-7, right-1.e-7)
        previous = np.roll(xs, 1)
        hits = np.flatnonzero((xs > at) != (previous > at))
        intersections = [float(raw_y[i-1]) + (at-previous[i])/(xs[i]-previous[i])*
                         (float(raw_y[i])-float(raw_y[i-1])) for i in hits]
        return .5*(min(intersections) + max(intersections))

    for edge in edges:
        if edge[0] <= x <= edge[1]:
            return float(center(edge, x))
    before = [p for p in edges if p[1] < x]
    after = [p for p in edges if p[0] > x]
    if not before or not after:
        raise ValueError("No dotted curve brackets this hour")
    left, right = max(before, key=lambda p:p[1]), min(after, key=lambda p:p[0])
    return float(np.interp(x, [left[1],right[0]], [center(left,left[1]),center(right,right[0])]))


def figure(svg, switch_hours, control_hours):
    if digest(svg) != SVG_SHA:
        raise ValueError("Unexpected figure")
    switches, controls = ({medium:[] for medium in COLORS.values()} for _ in range(2))
    for node in ET.parse(svg).findall(".//{*}path"):
        path = node.get("d")
        medium = COLORS.get(node.get("fill"))
        if medium and 27 <= path.count("Z") <= 30 and 2700 < len(path.split()) < 3050:
            switches[medium].append([1+(182.94-dashed_center(path, X0+(X60-X0)*h/60))/10.5234
                                     for h in switch_hours])
        medium = COLORS.get(node.get("stroke"))
        if not medium or node.get("stroke-width") != "2.00866" or not control_hours:
            continue
        tokens = path.split()
        if len(tokens) < 600 or set(tokens[::3]) - {"L","M"}:
            continue
        scale = np.fromstring(node.get("transform")[7:-1], sep=",")
        x = np.array(tokens[1::3], dtype=float)*scale[0]+scale[4]
        if not 322.6 < x[0] < 324 or np.any(np.diff(x) <= 0) or x[-1] < 460:
            continue
        times = (x-X0)*60/(X60-X0)
        values = []
        for h in control_hours:
            if h == 0:
                values.append(1.)
                continue
            # Each well was normalized to exactly one at hour zero. One
            # mixture-stage interval is just shorter than the first frame.
            requested = max(h, times[0])
            y = ordinate(times,tokens[2::3],requested)*scale[3]+scale[5]
            value = 1+(182.94-y)/10.5234
            values.append(float(1+(value-1)*min(1.,h/times[0])))
        controls[medium].append(values)
    if any(len(wells) != 4 for wells in switches.values()) or (
            control_hours and any(len(wells) != 4 for wells in controls.values())):
        raise ValueError("Expected four switch or continuous wells per medium")
    return switches, controls


def growth_factors(reference, elapsed, mixture):
    factors = {name:reference(max(0., elapsed-delay)) for name,delay in DELAYS.items()}
    factors["persistence"] = 1.
    factors["state_mixture"] = sum(weight*reference(max(0.,elapsed-delay))
                                   for weight,delay in zip(mixture, MIX_DELAYS))
    return factors


def prefix(svg, reporter):
    delays = list(DELAYS.values()) + list(MIX_DELAYS)
    times = sorted({max(0.,h-24-lag) for h in TARGETS for lag in delays})
    switch, reference = figure(svg, [12,24], times)
    states,_ = labels(read_lo(reporter,160)["ZD"], 1)
    counts = np.bincount(states[states[:,-1]>=0,-1], minlength=3)
    return {"switch_12_24":switch, "control_hours":times, "control":reference,
            "state_counts":counts.tolist(), "svg_sha256":digest(svg), "reporter_sha256":digest(reporter)}


def freeze(source):
    observed = load(source)
    counts = np.asarray(observed["state_counts"])
    times = observed["control_hours"]
    locked = {}
    for arm, wells in observed["switch_12_24"].items():
        reference = dict(zip(times, np.exp(np.mean(np.log(observed["control"][arm]),axis=0))))
        early, anchor = np.asarray(wells).T
        locked[arm] = {}
        for hour in TARGETS:
            elapsed = hour - 24
            factors = growth_factors(reference.__getitem__, elapsed, counts/counts.sum())
            predictions = {name:(anchor*factor).tolist() for name,factor in factors.items()}
            predictions["own_pre_switch_rate"] = (anchor*(anchor/early)**(elapsed/12)).tolist()
            locked[arm][str(hour)] = predictions
    return {"prefix_sha256":digest(source),"implementation_sha256":digest(Path(__file__)), "arms":locked}


def score(svg, source, lock, expected):
    if digest(lock) != expected:
        raise ValueError("Forecast differs from expected hash")
    frozen, early = load(lock), load(source)
    if frozen["prefix_sha256"] != digest(source) or early["svg_sha256"] != digest(svg):
        raise ValueError("Wrong count figure or early observations")
    observed,_ = figure(svg, TARGETS, [])
    comparisons = {}
    for medium, wells in observed.items():
        other = "MM" if medium=="ZR" else "ZR"
        anchor = np.array(early["switch_12_24"][medium])[:,1]
        other_anchor = np.array(early["switch_12_24"][other])[:,1]
        for j,hour in enumerate(TARGETS):
            predictions = dict(frozen["arms"][medium][str(hour)])
            truth = np.array(wells)[:,j]
            other_fold = np.exp(np.median(np.log(np.array(observed[other])[:,j]/other_anchor)))
            preds_other = frozen["arms"][other][str(hour)]
            relative_reference = (predictions["instant"][0]/anchor[0])/(preds_other["instant"][0]/other_anchor[0])
            predictions["observed_other_switch"] = (anchor*other_fold).tolist()
            predictions["observed_other_reference_scaled"] = (anchor*other_fold*relative_reference).tolist()
            errors = {k:float(np.abs(np.log2(v/truth)).mean()) for k,v in predictions.items()}
            comparisons[f"{medium}/{hour}"] = {"observed":truth.tolist(),"predicted":predictions,"log2_mae":errors}
    return {"forecast_sha256":expected, "svg_sha256":digest(svg), "outcomes":comparisons}


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("phase", choices=["prefix","freeze","score"])
    cmd.add_argument("output", type=Path)
    for option in ("svg","reporter","early","locked"):
        cmd.add_argument("--"+option, type=Path)
    cmd.add_argument("--checksum")
    args = cmd.parse_args()
    if args.phase == "prefix":
        payload = prefix(args.svg,args.reporter)
    elif args.phase == "freeze":
        payload = freeze(args.early)
    else:
        payload = score(args.svg,args.early,args.locked,args.checksum)
    save(args.output,payload)
    print(digest(args.output))
