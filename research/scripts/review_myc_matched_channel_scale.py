"""Evaluate the MYC combination contrast on matched proteome and antibody reference scales."""
import argparse
from collections import Counter, defaultdict
import csv
from math import isfinite,log2
from pathlib import Path
import re

import numpy as np
import pandas as pd

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def describe(target, other):
    values=np.asarray(other)
    require(values.size>0 and isfinite(target) and np.isfinite(values).all(),"Empty or nonfinite reference set")
    middle=np.median(values)
    return dict(references=len(values),raw_MYC_fold=2**target,median_reference_fold=2**middle,
                reference_interquartile_folds=np.exp2(np.quantile(values,[.25,.75])).tolist(),
                MYC_per_reference_fold=2**(target-middle),MYC_percentile=100*np.mean(values<=target))


def score(directory, gross):
    earlier=RESULTS/"myc_cross_study_platforms.json"
    prior=read_json(earlier)
    path=directory/"abundance_gene_None.tsv"
    require(sha(path)==prior["source_sha256"][path.name],"Incorrect TMT channel data")
    with path.open() as source:
        rows=list(csv.DictReader(source,delimiter="\t"))
    counts=Counter(row["Index"] for row in rows)
    enrolled={r["Index"]:r for r in rows if counts[r["Index"]]==1 and ";" not in r["ProteinID"] and
              int(float(r["NumberPSM"]))>=3 and r["Index"] and not r["Index"].startswith(("re_","rev_","contam_"))}
    common={g:v["antibody"] for g,v in prior["shared_antibodies"].items() if v["PSMs"]>=3 and g!="MYC"}
    require(set(common)<=set(enrolled),"Missing previously certified matched proteins")
    assay=read_json(RESULTS/"tgfb_myc_matched_signaling_markers.json.gz")
    matrix_path=gross/"gross_7.xlsx"
    require(sha(matrix_path)==assay["sources"][matrix_path.name],"Gross collection mismatch")
    matrix=pd.read_excel(matrix_path,sheet_name="MDD_RPPA_Level3").set_index("antibody")
    tmt_results,gross_results={},{}
    for hour in (1,24):
        tmt_results[hour],gross_results[hour]={},{}
        for a,b in (("egf_tgf","egf"),("egf","pbs"),("egf_tgf","pbs"),("tgf","pbs")):
            ka,kb=f"{a}_{hour}hr",f"{b}_{hour}hr"
            ratios={g:log2(float(v[ka])/float(v[kb])) for g,v in enrolled.items() if min(float(v[ka]),float(v[kb]))>0}
            target=ratios["MYC"]
            values={g:v for g,v in ratios.items() if g!="MYC"}
            histones=defaultdict(list)
            for g,y in values.items():
                entry=re.fullmatch(r"(H2A|H2B|H3|H4)C[0-9]+",g)
                if entry:
                    histones[entry[1]].append(y)
            summaries={k:describe(target,list(x)) for k,x in
                       (("complete_proteome",values.values()),("shared_total_antibodies",[values[g] for g in common]),
                        ("histone_family_gene_groups",[np.median(f) for f in histones.values()]))}
            summaries["histone_group_counts"]={k:len(v) for k,v in histones.items()}
            tmt_results[hour][a+"_vs_"+b]=summaries
            if a=="tgf":continue
            grid=assay["Gross"][str(hour)]["specimens"]
            ids={"egf_tgf":"TGFB","egf":"EGF","pbs":"PBS"}
            left,right=grid[ids[a]],grid[ids[b]]
            observed={g:matrix.loc[p,left].to_numpy(float)-matrix.loc[p,right].to_numpy(float) for g,p in
                      {**common,"MYC":"c-Myc"}.items()}
            medians=np.median(np.array([observed[g] for g in common]),axis=0)
            per_culture={tag:describe(observed["MYC"][j],[observed[g][j] for g in common]) for j,tag in enumerate("ABC")}
            gross_results[hour][a+"_vs_"+b]=dict(physical_cultures=per_culture,
                mean_paired_MYC_fold=2**observed["MYC"].mean(),MYC_per_paired_panel_fold=2**(observed["MYC"]-medians).mean())
    supplemental=directory/"mmc2.csv"
    require(sha(supplemental)=="0109b6a44d07c2d3c15e7e8fc9bf9bee406c0fbf2b8a7ccd7bbab2eb26874a57","Different supplemental table")
    with supplemental.open(encoding="utf-8-sig") as stream:
        released=next(csv.reader(stream))
    return dict(McLean=tmt_results,Gross=gross_results,shared_reference_symbols=sorted(common),
                published_Table_S1_columns=released,sources={p.name:sha(p) for p in (earlier,path,matrix_path,supplemental)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("gross",type=Path)
    args=cli.parse_args()
    save(RESULTS/"myc_matched_channel_scale.json.gz",score(args.directory,args.gross))
