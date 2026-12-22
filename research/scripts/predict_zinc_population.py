"""Forecast counts during continuous minimal-medium growth or zinc deprivation of MCF10A cells."""
import argparse
import json
from math import exp, isfinite, log
from pathlib import Path

from lineage_clock import load


def forecast(condition, hour, count_at_12h, initial_count, results):
    if condition not in ("minimal","strong-deficiency") or hour not in (24,48):
        raise ValueError("Expected minimal medium or strong zinc deficiency and a target at hour 24 or 48")
    if not isfinite(count_at_12h) or count_at_12h <= 0:
        raise ValueError("Expected a positive finite count at 12 hours")
    if initial_count is not None and (not isfinite(initial_count) or initial_count <= 0):
        raise ValueError("Expected a positive finite initial count")
    arm = "MM" if condition == "minimal" else "ZD"
    donor_early = load(results/"fate_transfer_count_prefix.json.gz")[arm]
    donor_late = load(results/"fate_transfer_count_scores.json.gz")["outcomes"][f"{arm}/{hour}"]["observed"]
    if len(donor_early) != 4 or len(donor_late) != 4:
        raise ValueError("Expected four measured donor wells")
    # Each plotted donor curve is normalized to its own starting density.
    # Use a within-well fold and average on the log scale before transfer.
    fold = exp(sum(log(late/early[1]) for early,late in zip(donor_early,donor_late))/4)
    answer = {"condition":condition, "hours_since_medium_change":hour, "donor_growth_fold_since_12h":fold,
              "measured_donor_count":count_at_12h*fold}
    if condition=="strong-deficiency":
        answer["condition_arrest_count"]=count_at_12h
    elif initial_count is not None:
        answer["condition_arrest_count"]=count_at_12h*(count_at_12h/initial_count)**((hour-12)/12)
    return answer


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition",choices=("minimal","strong-deficiency"),required=True)
    parser.add_argument("--hours",type=int,choices=(24,48),required=True)
    parser.add_argument("--count-at-12h",type=float,required=True)
    parser.add_argument("--initial-count",type=float,help="Also calculate the control's own early-growth forecast")
    args=parser.parse_args()
    try:
        print(json.dumps(forecast(args.condition,args.hours,args.count_at_12h,args.initial_count,
                                  Path(__file__).resolve().parents[1]/"results"),indent=2))
    except ValueError as exc:
        parser.error(str(exc))
