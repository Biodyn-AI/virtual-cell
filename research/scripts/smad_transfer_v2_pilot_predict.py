"""Predict 16-hour MCF10A RNA log₂ changes from a target-lab expression panel."""
import argparse
import csv
from pathlib import Path

import numpy as np

from smad_transfer_v2_pilot import PRIMARY, predictions


def predict(model, rows, method):
    panel=set(model["all_excluded_ids"])
    measurements={}
    for row in rows:
        gene=row["gene_id"].split(".")[0]
        if gene not in panel or gene in measurements:
            raise ValueError(f"Expected unique registered intervention-panel RNA: {gene}")
        value=float(row["log2_change"])
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite RNA change for {gene}")
        measurements[gene]=value
    genes=list(model["genes"])
    indices=[i for i,g in enumerate(genes) if g in measurements]
    if len(indices)<15:
        raise ValueError("At least 15 pilot RNAs shared with the four donor studies are required")
    y=np.array([measurements[genes[i]] for i in indices])
    penalty=model["training_penalties"]
    bank,_,_=predictions(model["source_profiles"],indices,y,{False:penalty[0],True:penalty[1]})
    if method not in bank:
        raise ValueError(f"Unknown method {method}; options are {list(bank)}")
    return bank[method]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","pilot_tsv","output_tsv"):p.add_argument(name,type=Path)
    p.add_argument("--method",default=PRIMARY)
    args=p.parse_args()
    with np.load(args.model,allow_pickle=False) as model, args.pilot_tsv.open() as pilot:
        estimate=predict(model,csv.DictReader(pilot,delimiter="\t"),args.method)
        panel=set(model["all_excluded_ids"])
        with args.output_tsv.open("w",newline="") as out:
            writer=csv.writer(out,delimiter="\t")
            writer.writerow(["gene_id","predicted_log2_change","registered_pilot_gene"])
            writer.writerows((g,float(v),int(g in panel)) for g,v in zip(model["genes"],estimate))
