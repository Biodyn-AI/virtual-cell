"""Forecast 72-hour drug fractions from 48-hour nuclei and the 72-hour vehicle threshold."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hms48_source import FIXED, archive_rows, digest
from lineage_clock import load, save
from rb_rebound_72 import HASHES, QUANTILES
from rb_rebound_72_threshold import fraction


COLUMNS = {"registered_RB":"Cy3_0002", "integrated_DAPI":"IntDAPI", "nuclear_area":"Area"}


def read_columns(raw, hour, vehicle_only=False):
    accession,screen=FIXED[hour]
    if digest(raw/f"LDS-{accession}.tar.gz")!=HASHES[hour]:
        raise ValueError("Unexpected nuclear archive")
    wells=defaultdict(list)
    for row in archive_rows(raw,accession,screen):
        if vehicle_only and row["DrugName"]!="DMSO":
            continue
        key=(row["DrugName"], float(row["Conc"]), row["well"])
        wells[key].append([float(row[c]) for c in COLUMNS.values()])
    groups=defaultdict(list)
    for (drug,dose,_),cells in wells.items():
        if not np.isfinite(cells).all():
            raise ValueError("Unexpected non-finite readout")
        groups[drug,dose].append(np.sort(cells,axis=0))
    return groups


def gated_rules(wells, old_cut, new_cut, vehicle):
    carried = fraction(wells,old_cut)
    updated = fraction(wells,new_cut)
    return {"vehicle":vehicle,"persistence":carried,"new_cut":updated,
            "half_new_cut_vehicle":.5*(vehicle+updated),"half_persistence_vehicle":.5*(vehicle+carried)}


def freeze(raw):
    donor=read_columns(raw,48)
    vehicle_only=read_columns(raw,72,vehicle_only=True)
    if set(vehicle_only)!={("DMSO",0.)}:
        raise ValueError("Unexpected drug in the target vehicle extract")
    cuts=[np.quantile(np.concatenate(g["DMSO",0.]),QUANTILES,axis=0) for g in (donor,vehicle_only)]
    predictions={}
    for i,name in enumerate(COLUMNS):
        gates={}
        for j,q in enumerate(QUANTILES):
            cut1,cut2=[c[j,i] for c in cuts]
            by_drug=defaultdict(dict)
            for (drug,dose),wells in donor.items():
                if drug!="DMSO":
                    by_drug[drug][str(dose)]=gated_rules([w[:,i] for w in wells],cut1,cut2,1-q)
            gates[str(q)]={"cut48":float(cut1),"cut72":float(cut2),"predictions":dict(by_drug)}
        predictions[name]=gates
    return {"archives":{str(h):HASHES[h] for h in (48,72)},"channels":COLUMNS,"forecasts":predictions}


def score(raw, frozen):
    target=read_columns(raw,72)
    outcomes={}
    for i,name in enumerate(COLUMNS):
        gates={}
        for q,calibration in frozen["forecasts"][name].items():
            by_drug={}
            for drug,levels in calibration["predictions"].items():
                measured={}
                errors=defaultdict(list)
                for dose,pred in levels.items():
                    obs=fraction([w[:,i] for w in target[drug,float(dose)]],calibration["cut72"])
                    measured[dose]=obs
                    for method,estimate in pred.items():
                        errors[method].append(abs(estimate-obs))
                by_drug[drug]={"observed":measured,"mae":{m:float(np.mean(v)) for m,v in errors.items()}}
            methods=next(iter(by_drug.values()))["mae"]
            gates[q]={"drugs":by_drug,"macro_mae":{m:float(np.mean([v["mae"][m] for v in by_drug.values()])) for m in methods}}
        outcomes[name]=gates
    return {"scores":outcomes}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","score"))
    cli.add_argument("raw",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--frozen",type=Path)
    args=cli.parse_args()
    if args.stage=="freeze":
        report=freeze(args.raw)
    else:
        if args.frozen is None or digest(args.frozen)!="42a157131d31c9ba08cf85d770f0629d63343bdd2f5f292f330122d3af532589":
            cli.error("Supply the original current-vehicle forecasts")
        report=score(args.raw,load(args.frozen))
        report["frozen_sha256"]=digest(args.frozen)
    save(args.output,report)
