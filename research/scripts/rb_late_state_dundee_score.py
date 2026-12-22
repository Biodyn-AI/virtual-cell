"""Validate late high-pRB fractions in Dundee's explicitly tabulated independent assay."""
import argparse
import json
from pathlib import Path

import numpy as np

from lineage_clock import load, save
from rb_independent_division import digest
from rb_late_state_dundee import PDF_SHA


TABLE_SHA = "c2ed5a81554436257c1b2d60dc806a49027b8e0140e5d7aee72c8707051f6829"


def evaluate(raw, frozen):
    table = raw/"dundee-fraction-table.json"
    if digest(table) != TABLE_SHA or digest(raw/"crozier.pdf") != PDF_SHA:
        raise ValueError("Unexpected Dundee original or verified numerical transcription")
    values = json.loads(table.read_text())
    hours = values["hours"]
    positive = {name:(1-np.array(series)/100) for name,series in values["percent_pRB_negative"].items()}
    cases = {}
    for genotype, series in positive.items():
        group = {}
        for h in (24,32,48,72):
            j = hours.index(h)
            actual = series[j]
            prior_slope = (series[j-1]-series[j-2])/(hours[j-1]-hours[j-2])
            estimates = dict(frozen["predictions_fraction"])
            estimates.update(last_fraction=series[j-1], last_two_slope_bounded=float(np.clip(
                series[j-1]+prior_slope*(h-hours[j-1]),0,1)),
                other_genotype_same_clock=positive["p21KO" if genotype=="WT" else "WT"][j])
            group[str(h)] = {"observed":actual,"forecasts":estimates,"abs_error_pp":{k:100*abs(v-actual) for k,v in estimates.items()}}
        cases[genotype]=group
    return {"cases":cases,"source":values,"transcription_sha256":TABLE_SHA}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","frozen","out"):
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    report=evaluate(args.raw,load(args.frozen))
    save(args.out,dict(**report,forecast_sha256=digest(args.frozen)))
