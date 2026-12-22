"""Score native protein stocks following OSM in McLean mass spectrometry and Gross RPPA."""
import argparse
from collections import defaultdict
import csv
from math import isfinite,log2
from pathlib import Path
import re

from audit_myc_protein_per_rna_panel import reference_antibodies
from forecast_osm_native_proteins import OUT
from forecast_osm_stat3_rna import FORECAST
from score_egf_convergence import panel_score
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_gross_rppa_erk import MATRIX_SHA256

SEAL="990264c9427947ac331bd788049e6797c8976816ba6afb72693cf9cd053f820f"


def qualified_tmt(rows,drug,control,hour):
    if len(rows)!=1 or int(float(rows[0]["NumberPSM"]))<3 or not re.fullmatch(r"[A-Z0-9]{6,10}(?:-\d+)?",rows[0]["ProteinID"]):
        return None
    amounts=[float(rows[0][f"{a}_{hour}hr"]) for a in (drug,control)]
    return log2(amounts[0]/amounts[1]) if all(isfinite(v) and v>0 for v in amounts) else None


def run(directory):
    cells=RESULTS/"osm_native_finite_tight.json.gz"
    require(sha(OUT)==SEAL,"Changed native protein forecast")
    source=read_json(OUT)
    require(sha(cells)==source["previous_sha256"],"Original RNA run no longer agrees")
    rna=read_json(cells)["arms"]
    proteins=source["proteins"]
    history=read_json(FORECAST)["historical"]
    inputs={"osm-protein.tsv":"f3797927b6f43e85aa9a1e00c503bd7377f514c13c6a1a1e874786e6ffe80ffb",
            "osm-antibodies.csv":"8246fb3191b93d8604eb41cbd04e8dfd0c0bf3ac1a19f40fb52f5375dd508589","rppa.csv":MATRIX_SHA256}
    require(all(sha(directory/n)==v for n,v in inputs.items()),"Changed physical proteomics assay")
    with (directory/"osm-antibodies.csv").open() as stream:
        antibodies=reference_antibodies(csv.DictReader(stream))
    tmt=defaultdict(list)
    with (directory/"osm-protein.tsv").open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            if row["Index"] in proteins["PBS"]:
                tmt[row["Index"]].append(row)
    with (directory/"rppa.csv").open() as stream:
        matrix={r["antibody"]:r for r in csv.DictReader(stream)}
    reports={}
    for drug,control in (("OSM","PBS"),("EGF_OSM","EGF")):
        comparisons={}
        for h in (1,24):
            i=source["minutes"].index(60*h)
            actual=defaultdict(dict)
            for g in proteins[drug]:
                ms=qualified_tmt(tmt[g],drug.lower(),control.lower(),h)
                if ms is not None:
                    actual["McLean_TMT"][g]=[ms]
                antibody=antibodies.get(g)
                if drug=="OSM" and antibody in matrix:
                    row=matrix[antibody]
                    value=float(row[f"OSM_{h}"])-float(row[f"PBS_{h}"])
                    if isfinite(value):
                        actual["Gross_RPPA"][g]=[value]
            models={name:{g:[log2(table[drug][g][i]/table[control][g][i])] for g in proteins[drug]}
                    for name,table in (("native_protein",proteins),("native_RNA",{k:v["rna_nM"] for k,v in rna.items()}))}
            comparisons[h]={name:panel_score(values,models,history) for name,values in actual.items()}
        reports[drug+"_vs_"+control]=comparisons
    covered={g:dict(antibody=antibodies.get(g),TMT=[dict(accession=r["ProteinID"],PSMs=r["NumberPSM"]) for r in tmt[g]])
             for g in proteins["PBS"]}
    return dict(forecast_sha256=SEAL,input_sha256=inputs,conditions=reports,assays=covered)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    save(RESULTS/"osm_native_whole_protein_transfer.json.gz",run(cli.parse_args().directory))
