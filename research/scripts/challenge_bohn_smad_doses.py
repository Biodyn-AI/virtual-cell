"""Generate and test state-conditioned, dose-resolved MCF10A SMAD2 trajectories."""
import argparse
from hashlib import sha256
from pathlib import Path
import zipfile

import numpy as np

from forecast_bohn_smad_state import OUT, SOURCE, STATES, centered_excess, experiment
from forecast_tgfb_smad_rna import smad_signals
from score_flat90_transfer import RESULTS, ROOT, require, read_json, save, sha

DOSES = (1.,2.5,5.,25.,100.)
PLAN = ROOT/"docs/TGFB_SMAD_DOSE_TRANSFER_PLAN.md"
PREDICTIONS = RESULTS/"bohn_smad_held_dose_forecasts.json.gz"


def transfer(dose_signal, reference, measured_state):
    ratio = np.divide(dose_signal,reference,out=np.zeros_like(reference),where=reference>1e-10)
    return np.clip(ratio,0.,1.)*measured_state


def forecast(omex):
    require(sha(OUT) == "dedd8dc32ce3cd58717d4271ee4b54e680cb727d488a239d874c7aa234343003", "Changed prepared state input")
    donor = read_json(OUT)
    time = np.array(donor["minutes"])
    curves = smad_signals(omex,.5,(0.,*DOSES))
    indices = (time/.5).astype(int)
    require(np.array_equal(.5*indices,time), "Titration sampling off registered grid")
    excess = {dose:(np.array(curves[dose])-curves[0.])[indices] for dose in DOSES}
    reference = excess[100.]
    mean_curves = {state:np.mean(donor["repeat_excess"][state],axis=0) for state in STATES}
    scale = mean_curves["Proliferating"].max()/reference.max()
    forecast_curves = {}
    for state,measured in mean_curves.items():
        forecast_curves[state] = {}
        for dose,curve in excess.items():
            forecast_curves[state][dose] = dict(constant=np.zeros_like(time).tolist(),
                population=(scale*curve).tolist(),peak_scaled=(measured.max()/reference.max()*curve).tolist(),
                state_trajectory=transfer(curve,reference,measured).tolist())
    return dict(minutes=time.tolist(), curves=forecast_curves, source_100pM_sha256=sha(OUT),
                upstream_combine_sha256=sha(omex),plan_sha256=sha(PLAN), runner_sha256=sha(Path(__file__)))


def score(archive, seal):
    require(sha(PREDICTIONS) == seal and sha(archive) == "4d794a78bb5f61a288b516c1cd6344bfc9436aed8ab55684a00d88fd563c3943",
            "Changed signed forecasts or original source")
    fitted = read_json(PREDICTIONS)
    require(fitted["plan_sha256"]==sha(PLAN), "Changed dose challenge enrollment")
    registry = read_json(SOURCE)
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            if member.filename.startswith("LigandTitration_"):
                registry["members"][member.filename] = dict(crc32=f"{member.CRC:08x}",bytes=member.file_size)
    times,raw = experiment(archive,"LigandTitration",registry)
    groups = {name.split(",")[0]:a for name,a in raw.items()}
    donor_time,donor = experiment(archive,"ComparisonProliferatingQuiescent",registry)
    require(np.array_equal(times,donor_time), "Original and receiving records use different image clocks")
    # Detect complete identical traces between the previously used 100 pM experiment
    # and the held plates, including their vehicle wells.
    old = {sha256(col.tobytes()).digest() for a in donor.values() for col in a.T}
    overlaps = {k:sum(sha256(col.tobytes()).digest() in old for col in a.T) for k,a in groups.items() if "GDF" not in k}
    start, = np.flatnonzero(times==60)
    t = times[start:]-times[start]
    require(fitted["minutes"]==t.tolist(), "Imaging and forecast clocks differ")
    output = {}
    for state in STATES:
        control = np.median(groups[state+"-control"],axis=1)
        output[state] = {}
        for dose in DOSES:
            label = f"{state}-TGFbeta-{dose:g}pM"
            treated = np.median(groups[label],axis=1)
            observed = centered_excess(treated,control,start)
            forecasts = fitted["curves"][state][str(dose)]
            metrics = {}
            for mode,curve in {"observed":observed, **forecasts}.items():
                v = np.asarray(curve)
                metrics[mode] = dict(peak=v.max(), peak_minute=t[np.argmax(v)],
                    auc_ratio_minutes={str(end):np.trapezoid(v[t<=end],t[t<=end]) for end in (180,360,1380)},
                    mae=np.abs(v-observed).mean(), early_mae=np.abs(v[t<=180]-observed[t<=180]).mean(),
                    late_mae=np.abs(v[t>=180]-observed[t>=180]).mean())
            output[state][dose] = dict(cells=groups[label].shape[1],observed_curve=observed.tolist(),metrics=metrics)
    return dict(responses=output,exact_trace_overlap=overlaps,held_doses=list(DOSES[:-1]),
                repeated_calibration_dose=100.,forecast_sha256=seal,archive_sha256=sha(archive))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("forecast","score"))
    cli.add_argument("source",type=Path)
    cli.add_argument("--seal")
    args=cli.parse_args()
    path=PREDICTIONS if args.mode=="forecast" else RESULTS/"bohn_smad_held_dose_score.json.gz"
    save(path,forecast(args.source) if args.mode=="forecast" else score(args.source,args.seal))
    print(sha(path))
