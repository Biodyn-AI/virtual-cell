"""Evaluate the independently fitted MYC coefficient in the original Freiburg, Iowa and Boston preparations."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

from forecast_tgfb_myc_repression import FIT
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_myc_late_rna import MYC, REFS
from score_tgfb_cross_lab import iowa_early, iowa_late, boston
from score_tgfb_smad_rna import paired_summary


def paired_freiburg(samples, counts, factors):
    require(len(samples)==len(counts)==len(factors), "Unmatched physical libraries")
    abundance=np.log2(np.asarray(counts)/np.asarray(factors)+.5)
    references={s["block"]: abundance[i] for i,s in enumerate(samples) if s["minute"]==0}
    observations=defaultdict(list)
    for i,s in enumerate(samples):
        if s["minute"] in (180,360,720,1440):
            observations[s["minute"]].append(float(abundance[i]-references[s["block"]]))
    return observations


def freiburg(directory):
    previous=read_json(RESULTS/"tgfb_smad_freiburg_rna.json.gz")
    path=directory/"held-counts.txt.gz"
    require(sha(path)==previous["source_sha256"],"Different Freiburg matrix")
    with gzip.open(path,"rt") as stream:
        reader=csv.reader(stream,delimiter="\t")
        header=next(reader)
        samples=[previous["samples"][s] for s in header]
        rows=[r for r in reader if r[0].split(".")[0]==MYC.split(".")[0]]
    require(len(rows)==1,"Ambiguous MYC expression")
    counts=list(map(int,rows[0][1:]))
    require(min(c for s,c in zip(samples,counts) if s["minute"]==0)>=10,"MYC abundance below floor")
    return {m:paired_freiburg(samples,counts,v["size_factors"]) for m,v in previous["scores"].items()}


def score(directory, hgnc):
    require(sha(FIT)=="ad89bd97f7aa991d6fa0764fcddf92428a8da2021c7e9251a4a3c45109e125d9", "Changed MYC donor")
    fit=read_json(FIT)
    roster={"MYC":{"id":MYC.split(".")[0],"transcripts":list(REFS)}}
    freiburg_values=freiburg(directory)
    sources={"Freiburg":(200.,freiburg_values["median_ratio"]),"Freiburg_CPM":(200.,freiburg_values["CPM"]),
             "Iowa_90min":(200.,iowa_early(directory,roster,roster)[0]["MYC"]),
             "Iowa_24h":(200.,iowa_late(directory,roster)[0]["MYC"]),
             "Boston":(400.,boston(directory,hgnc,roster)[0]["MYC"])}
    outputs={}
    for name,(dose,values) in sources.items():
        errors={"constant":paired_summary(values,{m:0. for m in values})}
        for lifetime,profiles in fit["variants"].items():
            for variant,row in profiles.items():
                forecast=dict(zip(fit["recipient_minutes"],row["recipient_log2"][str(dose)]))
                errors[lifetime+"_"+variant]=paired_summary(values,forecast)
        outputs[name]=dict(observed=values,errors=errors)
    return dict(donor_sha256=sha(FIT),studies=outputs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("hgnc",type=Path)
    args=parser.parse_args()
    save(RESULTS/"tgfb_myc_cross_lab_rna.json.gz",score(args.directory,args.hgnc))
