"""Six-hour EGF+OSM+TGFβ count forecast from a target prefix and historical component treatments."""
import argparse
import json
from math import isfinite
from pathlib import Path
from multiculture_count_combination import forecast,run_block

COMPONENTS=("PBS","EGF","OSM","TGFB","EGF_OSM","EGF_TGFB","OSM_TGFB")


def block(label):
    if not isinstance(label,str) or not label:raise ValueError("Provide distinct, nonempty acquisition run IDs")
    return run_block(label) if label.startswith("LI_I_L_") else label


def read_snapshots(times,samples):
    if len(times)!=len(samples) or any(len(values)!=4 for values in samples):
        raise ValueError("Expected four field counts per acquisition time")
    if any(not isinstance(v,(int,float)) or not isfinite(v) or v<0 for values in samples for v in values):
        raise ValueError("Field counts must be finite and nonnegative")
    return dict(zip(times,samples))


def predict(document):
    h=document["origin"]
    if not isinstance(h,(int,float)) or not isfinite(h) or not 6<=h<=18:
        raise ValueError("Supply a decision 6–18 h after treatment")
    times=[h-6,h-4,h-2,h]
    held=read_snapshots(times,document["target_prefix"])
    donor_runs=document["donor_runs"]
    reference_ids=[block(k) for k in donor_runs]
    if block(document["held_run"]) in reference_ids or len(reference_ids)!=len(set(reference_ids)):
        raise ValueError("Exclude the receiving run, its sibling plates and duplicated historical runs")
    if len(donor_runs)<2:raise ValueError("At least two historical runs are required")
    records={arm:[] for arm in COMPONENTS}
    for arms in donor_runs.values():
        for arm in COMPONENTS:
            if arm not in arms:raise ValueError("Missing historical treatment "+arm)
            records[arm].append(read_snapshots([*times,h+6],arms[arm]))
    estimate=forecast(held,records,("EGF","OSM","TGFB"),h)["subset_curve_mixture"]
    return dict(hours_after_treatment=h+6,horizon_hours=6,fields=4,total_count=estimate,
                mean_count_per_field=estimate/4,method="proper-subset growth-curve mixture")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="JSON with origin, held_run, four target_prefix snapshots, and five snapshots per dose-matched historical component in donor_runs")
    args=parser.parse_args()
    try:
        print(json.dumps(predict(json.loads(args.input.read_text())),indent=2))
    except (KeyError,TypeError,ValueError) as error:parser.error(str(error))
