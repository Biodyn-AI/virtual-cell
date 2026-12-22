"""Transfer observed MCF10A SMAD trajectories to frozen, native RNA production and clearance laws."""
import argparse
from io import BytesIO
from pathlib import Path
import zipfile
import zlib

import numpy as np

from forecast_tgfb_myc_repression import FIT
from forecast_tgfb_rna_delay import delayed_activity
from forecast_tgfb_smad_rna import exponential_response
from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from score_tgfb_smad_rna import SEALED, SEAL

PLAN = ROOT / "docs/TGFB_CONDITIONED_SMAD_PLAN.md"
SOURCE = RESULTS / "bohn_smad_imaging_source.json"
OUT = RESULTS / "bohn_smad_quiescent_rna_forecasts.json.gz"
STATES = ("Proliferating", "Quiescent")


def centered_excess(treated, control, start):
    difference = np.asarray(treated) - np.asarray(control)
    return difference[start:] - difference[start]


def cell_peaks(values, time, first, last):
    window = (time >= first) & (time <= last)
    require(window.any(), "Requested peak window outside time grid")
    peaks = np.max(values[window], axis=0)
    return dict(cells=len(peaks), median_peak_ratio=np.median(peaks), q25_q75=np.quantile(peaks,[.25,.75]).tolist())


def experiment(source, prefix, registry):
    def member(suffix):
        name = prefix + "_" + suffix + ".csv"
        if source.is_dir():
            body = (source / name).read_bytes()
        else:
            with zipfile.ZipFile(source) as archive:
                body = archive.read(name)
        expected = registry["members"][name]
        require(len(body) == expected["bytes"] and f"{zlib.crc32(body):08x}" == expected["crc32"], "Wrong imaging member " + name)
        return body
    names = member("conditions").decode().splitlines()
    time = np.loadtxt(BytesIO(member("timeLine")), delimiter=",")
    labels = np.loadtxt(BytesIO(member("map")), delimiter=",", dtype=int)
    values = np.loadtxt(BytesIO(member("data")), delimiter=",")
    require(values.shape == (len(time),len(labels)) and np.isfinite(values).all() and np.all(np.diff(time)>0)
            and list(np.unique(labels)) == list(range(1,len(names)+1)), "Inconsistent physical cell mapping")
    return time, {name:values[:,labels == i] for i,name in enumerate(names,1)}


def forecast(source):
    require(sha(SEALED) == SEAL and sha(FIT) == "ad89bd97f7aa991d6fa0764fcddf92428a8da2021c7e9251a4a3c45109e125d9",
            "Changed original RNA law or donor")
    registry = read_json(SOURCE)
    time, groups = experiment(source, "ComparisonProliferatingQuiescent", registry)
    start, = np.flatnonzero(time == 60.)  # Bohn Figure 1B/C marks TGFβ addition at one hour.
    minutes = time[start:] - time[start]
    curves, counts = {}, {}
    for state in STATES:
        replicates, counts[state] = [], []
        for r in (1,2,3):
            treated, control = [groups[f"{state}-{ligand}-repeat-{r}"] for ligand in ("TGFbeta","control")]
            medians = [np.median(cells,axis=1) for cells in (treated,control)]
            replicates.append(centered_excess(*medians, start))
            counts[state].append(dict(repeat=r, treated=treated.shape[1], control=control.shape[1]))
        curves[state] = np.asarray(replicates)
    mean_curve = {k:x.mean(axis=0) for k,x in curves.items()}
    scale = mean_curve["Proliferating"].max()
    require(scale > 0 and minutes[-1] >= 360., "No positive responsive proliferating reference or short exposure")
    donor = read_json(SEALED)
    step = donor["step_minutes"]
    grid = np.arange(0.,360.+step/2,step)
    inputs = {k:np.clip(np.interp(grid,minutes,v)/scale,0,1) for k,v in mean_curve.items()}
    inputs["Strasen"] = np.clip((np.asarray(donor["ratios"]["100.0"])-donor["ratios"]["0.0"])/donor["donor_max_excess"],0,1)[:len(grid)]
    roster = {g:{k:v[k] for k in ("id","half_minutes","gain")} for g,v in donor["genes"].items()}
    myc = read_json(FIT)["variants"]["native"]["direct"]
    roster["MYC"] = dict(id="ENSG00000136997", half_minutes=myc["half_minutes"], gain=myc["gain"])
    clocks = [180,360]
    ix = np.array(clocks)/step
    require(np.array_equal(ix,ix.astype(int)), "Clocks off integration grid")
    predictions = {}
    for name, signal in inputs.items():
        predictions[name] = {}
        for lag,delay in (("direct",0.),("delayed",480.)):
            effective = delayed_activity(signal,delay,step)
            predictions[name][lag] = {
                g:np.log2(1+v["gain"]*exponential_response(effective,v["half_minutes"],step)[ix.astype(int)]).tolist()
                for g,v in roster.items()}
    return dict(minutes=minutes.tolist(), repeat_cell_counts=counts, repeat_excess={k:v.tolist() for k,v in curves.items()},
                proliferating_normalizer=scale, expression_clocks=clocks, roster=roster, historical=donor["historical"],
                predictions=predictions, plan_sha256=sha(PLAN), imaging_registry_sha256=sha(SOURCE),
                donor_sha256=SEAL, myc_donor_sha256=sha(FIT), runner_sha256=sha(Path(__file__)))


def gradient(source):
    registry = read_json(SOURCE)
    reports = {}
    for prefix in ("EGFtimepoints","EGFRpathway","EGFSignalingVsCellCycle"):
        time, groups = experiment(source,prefix,registry)
        outcomes = {}
        for name,cells in groups.items():
            if "GDF" in name:
                continue
            if prefix == "EGFSignalingVsCellCycle":
                # Figure 1D adds TGFβ at hour 9 after EGF, with or without palbociclib.
                window = (540.,840.)
            else:
                # Match MATLAB 12:32 inclusive from Figure 1E/F, converted to zero-based
                # indices. The two source experiments acquired images at different intervals.
                window = (time[11],time[31])
            outcomes[name] = cell_peaks(cells,time,*window)
            outcomes[name]["median_curve"] = np.median(cells,axis=1).tolist()
        reports[prefix] = dict(minutes=time.tolist(), peak_window_minutes=window, groups=outcomes)
    return dict(experiments=reports, imaging_registry_sha256=sha(SOURCE), runner_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("forecast","gradient"))
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    path = OUT if args.mode == "forecast" else RESULTS/"bohn_smad_egf_timing_gradient.json.gz"
    save(path,forecast(args.source) if args.mode == "forecast" else gradient(args.source))
    print(sha(path))
