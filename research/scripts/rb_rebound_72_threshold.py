"""Describe how moving vehicle cutoffs and treated intensities change the measured fractions."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hms48_source import FIXED, archive_rows, digest
from lineage_clock import load, save
from rb_rebound_72 import CHANNELS, HASHES, PALBO, QUANTILES


def decompose(source_early_cut, source_late_cut, target_early_cut, target_late_cut):
    # Average both paths through the 2×2 counterfactual table to split the interaction equally.
    return {"change": target_late_cut-source_early_cut,
            "cutoff": .5*((source_late_cut-source_early_cut)+(target_late_cut-target_early_cut)),
            "treated": .5*((target_early_cut-source_early_cut)+(target_late_cut-source_late_cut))}


def intensities(raw, hour, column):
    accession, screen = FIXED[hour]
    if digest(raw/f"LDS-{accession}.tar.gz") != HASHES[hour]:
        raise ValueError("Unexpected nuclear archive")
    wells = defaultdict(lambda: defaultdict(list))
    for row in archive_rows(raw,accession,screen):
        drug = row["DrugName"]
        if drug in ("DMSO", PALBO):
            key="vehicle" if drug=="DMSO" else str(float(row["Conc"]))
            wells[key][row["well"]].append(float(row[column]))
    return {k:[np.sort(v) for v in w.values()] for k,w in wells.items()}


def fraction(wells, cutoff):
    return float(np.mean([1.-np.searchsorted(v, cutoff, side="right")/len(v) for v in wells]))


def describe(raw, frozen):
    doses = [str(d) for d in frozen["doses"]]
    profiles = {hour:intensities(raw,hour,CHANNELS[frozen["registered_rounds"][str(hour)]-1]) for hour in FIXED}
    thresholds = {hour:np.quantile(np.concatenate(rows["vehicle"]),QUANTILES) for hour,rows in profiles.items()}
    pairs = {}
    for start,end in ((24,48),(48,72),(24,72)):
        by_gate = {}
        for j,q in enumerate(QUANTILES):
            c1,c2=thresholds[start][j],thresholds[end][j]
            by_dose = {}
            for dose in doses:
                a,b,c,d=[fraction(profiles[hour][dose],cut) for hour,cut in ((start,c1),(start,c2),(end,c1),(end,c2))]
                by_dose[dose]={**decompose(a,b,c,d),"source_early_cut":a,"source_late_cut":b,
                              "target_early_cut":c,"target_late_cut":d}
            by_gate[str(q)]={"doses":by_dose,"mean":{k:float(np.mean([v[k] for v in by_dose.values()]))
                                                    for k in ("treated","cutoff","change")}}
        pairs[f"{start}_to_{end}"]=by_gate
    return {"registered_rounds":frozen["registered_rounds"],"archive_hashes":HASHES,
            "thresholds":{str(k):v.tolist() for k,v in thresholds.items()},"decomposition":pairs}


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("frozen",type=Path)
    cli.add_argument("output",type=Path)
    a=cli.parse_args()
    if digest(a.frozen)!="19f609c57c08c851dda0c5ab7fc1480daf94a6e284b1625bc7425829a28b64af":
        cli.error("Expected the original frozen calibration")
    save(a.output,describe(a.raw,load(a.frozen)))
