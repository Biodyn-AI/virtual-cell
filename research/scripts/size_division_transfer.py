"""Predict human cell-cycle timing from early nuclear area and past entry into S phase."""
import argparse
import gzip
import hashlib
import io
import json
import warnings
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.stats import rankdata

from phase_clock_transfer import write_json


def ranks(values):
    out = np.full(len(values), np.nan)
    good = np.isfinite(values) & (values > 0)
    out[good] = (rankdata(values[good]) - .5) / sum(good)
    return out


def early_inputs(area, gem_frame, interval, hours):
    last = 5 if hours == 0 else int(np.floor(hours * 60 / interval + 1.e-8))
    # Size is always measured just after birth. No later area is used as a predictor.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        early = np.nanmedian(np.where(area[:, 3:6] > 0, area[:, 3:6], np.nan), axis=1)
    valid = np.isfinite(area[:, last]) & (area[:, last] > 0)
    early[~valid] = np.nan
    # Ginzberg uses 1-based image frames with frame 1 at birth.
    g1 = np.where((gem_frame >= 1) & (gem_frame <= last + 1), (gem_frame - 1.) * interval / 60., -1.)
    return np.column_stack([ranks(early), g1, early / np.nanmedian(early)])


def conditional_sample(reference, rank, g1, age, *, size, phase):
    rank_src, g1_src, total = reference[:, :3].T
    if phase and g1 >= 0:
        projected = g1 + total - g1_src
        keep = projected > age
    else:
        projected = total
        keep = (total > age) & ((g1_src > age) if phase else True)
    if not keep.any():
        # An unobserved late phase is right censored; use the donor's residual
        # interval distribution as a fall-back instead of declaring immediate mitosis.
        return age + (total - g1_src)
    distance = np.zeros(len(reference))
    if size:
        distance += ((rank_src - rank) / .29) ** 2
    if phase and g1 >= 0:
        distance += ((g1_src - g1) / max(np.std(g1_src), .5)) ** 2
    distance = distance[keep]
    k = min(len(distance), max(10, int(np.ceil(.15 * len(distance))))) - 1
    return projected[keep][distance <= np.partition(distance, k)[k]]


def distribution_summary(times):
    return [float(np.median(times)), float(np.mean(times <= 24.))]


def projected_linear(ref, row, age, use_phase):
    rank, g1, _ = row
    t = ref[:, 2].copy()
    support = np.ones(len(ref), dtype=bool)
    cols = [np.ones(len(ref)), ref[:, 0] - .5]
    point = [1., rank - .5]
    if use_phase and g1 >= 0:
        t -= ref[:, 1]
        support = t > age - g1
        cols.append(ref[:, 1] - np.median(ref[:, 1]))
        point.append(g1 - np.median(ref[:, 1]))
    elif use_phase:
        support = ref[:, 1] > age
    if support.sum() < len(cols) + 2:
        return conditional_sample(ref, rank, g1, age, size=True, phase=use_phase)
    X = np.column_stack(cols)[support]
    coef = np.linalg.lstsq(X, t[support], rcond=None)[0]
    times = np.array(point) @ coef + (t[support] - X @ coef)
    if use_phase and g1 >= 0:
        times += g1
    later = times[times > age]
    return later if len(later) else age + np.maximum(0.25, t[support])


def forecast_one(row, clock, donors):
    rank, g1, ratio = row
    methods, joint = {}, {}
    for tag, ref in donors.items():
        for name, size, phase in (("age",False,False),("size",True,False),("phase",False,True),("size_phase",True,True)):
            samples = conditional_sample(ref, rank, g1, clock, size=size, phase=phase)
            methods[f"{tag}_{name}"] = distribution_summary(samples)
            if size and phase:
                joint[tag] = samples
        for phase in (False, True):
            samples = projected_linear(ref, row, clock, phase)
            methods[f"{tag}_linear" + ("_phase" if phase else "")] = distribution_summary(samples)
        timing = np.median(ref[:, 2])
        residual = ref[:, 2] - timing * np.log2(1 + 1 / ref[:, 3])
        times = timing * np.log2(1. + 1. / ratio) + residual
        after = times[times > clock]
        methods[f"{tag}_adder"] = distribution_summary(after if len(after) else ref[:, 2])
    # Equal-probability grids give each study exactly half of the mixture.
    grid = (np.arange(501) + .5) / 501
    methods["equal_donor_local"] = distribution_summary(np.concatenate([np.quantile(a, grid) for a in joint.values()]))
    return methods


def liu_reference(path, line):
    tab = loadmat(path, simplify_cells=True, variable_names=["Output_" + line])["Output_" + line]
    raw = np.array(tab[1:, [0,4,8]], dtype=float)
    keep = np.isfinite(raw).all(axis=1) & (raw > 0).all(axis=1) & (raw[:, 2] > raw[:, 1])
    mass, g1, total = raw[keep].T
    return np.column_stack([ranks(mass), g1, total, mass / np.median(mass)])


def ginzberg(path, line):
    label = {"RPE": "Rpe1", "HeLa": "HeLa"}[line]
    with ZipFile(path) as archive:
        name, = [n for n in archive.namelist() if n.endswith("DATA_" + label + "_Timelapse.mat")]
        tables = loadmat(io.BytesIO(archive.read(name)), simplify_cells=True, variable_names=["interval", "CtrlsGoodTraces"])
    records = tables["CtrlsGoodTraces"]
    intervals = tables.get("interval", np.repeat(15., len(records)))
    return [(i + 1, table, float(intervals[i])) for i, table in enumerate(records) if isinstance(table, dict)]


def local_reference(table, interval):
    inputs = early_inputs(table["Area"], table["GemRise"].astype(float), interval, 0)
    g1 = (np.asarray(table["GemRise"], dtype=float) - 1) * interval / 60.
    total = (np.asarray(table["Mentry"], dtype=float) - 1) * interval / 60.
    values = np.column_stack([inputs[:, 0], g1, total, inputs[:, 2]])
    return values[np.isfinite(values).all(axis=1) & (g1 >= 0) & (total > g1)]


def make_prefix(path):
    output = {}
    for line in ("HeLa", "RPE"):
        first, *others = ginzberg(path, line)
        batches = {}
        for series, table, interval in others:
            area = table["Area"]
            for h in (0,12):
                # At the decision the experimenter knows which tracked cells have entered mitosis.
                a = early_inputs(area, table["GemRise"].astype(float), interval, h)
                last = 5 if h == 0 else int(np.floor(h * 60 / interval + 1.e-8))
                at = last * interval / 60.
                entered = np.asarray(table["Mentry"], dtype=float)
                eligible = np.isfinite(a[:, 0]) & ((entered > last + 1) | ~np.isfinite(entered))
                batches[f"{series}_{h}"] = {"ids": np.flatnonzero(eligible).tolist(), "obs": a[eligible].tolist(), "clock": at}
        output[line] = {"local": local_reference(first[1], first[2]).tolist(), "batches": batches}
    return output


def freeze(prefix, liu):
    fit = json.loads(gzip.decompress(prefix.read_bytes()))
    output = {}
    for line, rows in fit.items():
        donors = {"Liu": liu_reference(liu, line), "local": np.array(rows["local"])}
        batches = {}
        for label, batch in rows["batches"].items():
            methods = {}
            for row in batch["obs"]:
                for name, pred in forecast_one(row, batch["clock"], donors).items():
                    methods.setdefault(name, []).append(pred)
            batches[label] = {"ids": batch["ids"], "clock": batch["clock"], "methods": methods}
        output[line] = {"batches": batches, "fits": {k: v.tolist() for k, v in donors.items()}}
    return {"lines": output, "hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (prefix, liu)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("prefix")
    p.add_argument("ginzberg", type=Path)
    p.add_argument("output", type=Path)
    f = sub.add_parser("freeze")
    for k in ("prefix","liu","output"):
        f.add_argument(k,type=Path)
    r = sub.add_parser("predict")
    r.add_argument("weights",type=Path)
    r.add_argument("cell",choices=("HeLa","RPE"))
    r.add_argument("--age", type=float, required=True)
    r.add_argument("--size-percentile", type=float, required=True)
    r.add_argument("--size-over-median", type=float, required=True)
    r.add_argument("--s-start",type=float, default=-1.)
    args = parser.parse_args()
    if args.mode == "predict":
        if not (0 <= args.age < 24 and 0 <= args.size_percentile <= 1 and args.size_over_median > 0 and
                (args.s_start == -1. or 0 <= args.s_start <= args.age)):
            parser.error("Invalid age, cell size or observed S-phase entry time")
        banks = json.loads(gzip.decompress(args.weights.read_bytes()))["lines"][args.cell]["fits"]
        print(json.dumps(forecast_one([args.size_percentile,args.s_start,args.size_over_median],args.age,
                                      {k: np.array(v) for k,v in banks.items()}),indent=2))
    else:
        d = make_prefix(args.ginzberg) if args.mode == "prefix" else freeze(args.prefix,args.liu)
        write_json(args.output,d)
        print(hashlib.sha256(args.output.read_bytes()).hexdigest())
