"""Check for MYC-associated downstream protein changes in the McLean specimen that measured MYC."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from review_myc_perturbation_footprint import expression_controls, quantify, score, verified
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def eligible_proteins(rows, psm):
    columns = [f"{arm}_{hour}hr" for hour in (1,24) for arm in ("pbs","egf")]
    valid = (rows["Index"].notna() & ~rows["Index"].duplicated(keep=False) &
             ~rows["Index"].str.startswith(("re_","rev_","contam_"),na=True) &
             rows["ProteinID"].notna() & ~rows["ProteinID"].str.contains(";",regex=False,na=True) &
             (rows["NumberPSM"] >= psm) & (rows[columns]>0).all(axis=1) & np.isfinite(rows[columns]).all(axis=1))
    return rows.loc[valid].set_index("Index")


def without_cycle(panel, excluded):
    return {a:[g for g in genes if g not in excluded] for a,genes in panel.items()}


def run(tmt_path, annotation_file, hallmarks):
    prior = read_json(RESULTS/"myc_paired_rna_protein_scale.json.gz")
    wanted = prior["inputs_sha256"]
    rows = pd.read_csv(verified(tmt_path,wanted["abundance_gene_None.tsv"]),sep="\t")
    _, names = quantify(verified(annotation_file,wanted[annotation_file.name]))
    source = {"acute":RESULTS/"myc_perturbation_footprint.json.gz","consensus":RESULTS/"myc_consensus_targets.json.gz"}
    panels = {}
    for key,path in source.items():
        archive = read_json(path)["panels"]["50"]
        enrolled = archive["EGF_panel"] if key=="consensus" else archive["panel"]
        panels[key] = {a:[names[g] for g in genes] for a,genes in enrolled.items()}
        require(sum(map(len,panels[key].values()))==len(set(sum(panels[key].values(),[]))),"Ambiguous target symbols")
    excluded = {"MYC",*(g for panel in panels.values() for genes in panel.values() for g in genes)}
    verified(hallmarks, "f22066af72e215ccb7b89d88e492c07e1eef17534c2ca7b0f9902cfecbbdd8e9")
    hallmark_names = {"HALLMARK_"+k for k in ("E2F_TARGETS","G2M_CHECKPOINT","MITOTIC_SPINDLE")}
    cycle_sets = {fields[0]:fields[2:] for line in hallmarks.read_text().splitlines()
                  if (fields:=line.split("\t"))[0] in hallmark_names}
    require(set(cycle_sets)==hallmark_names, "Missing cell cycle hallmark")
    cycle = set().union(*map(set,cycle_sets.values()))
    filtered = without_cycle(panels["consensus"],cycle)
    rnaseq = read_json(source["consensus"])["panels"]["50"]["EGF"]
    cycle_sensitivity = {"sets":sorted(cycle_sets),"union_size":len(cycle),"RNA_panel":filtered,
        "RNA":{s:score(pd.Series(record["gene_log2"]),filtered) for s,record in rnaseq.items()}}
    out = dict(cell_cycle_sensitivity=cycle_sensitivity,panels=panels, results={}, hashes={p.name:sha(p) for p in [tmt_path,annotation_file,hallmarks,*source.values()]})
    for threshold in (3,10):
        table = eligible_proteins(rows, threshold)
        contrasts = {hour:np.log2(table[f"egf_{hour}hr"]/table[f"pbs_{hour}hr"]) for hour in (1,24)}
        primary = {}
        for key, panel in panels.items():
            available = {d:[g for g in genes if g in table.index] for d,genes in panel.items()}
            present = sum(available.values(),[])
            mapping = expression_controls(available,np.log2(table["pbs_24hr"]),excluded)
            controls = {d:[mapping[g] for g in genes] for d,genes in available.items()}
            clocks = {}
            for hour,f in contrasts.items():
                shifted = pd.Series({g:f[g]-f[mapping[g]] for g in present})
                holdout = {}
                for gene in present:
                    remaining = {d:[g for g in genes if g!=gene] for d,genes in available.items()}
                    if all(remaining.values()):
                        holdout[gene] = score(f,remaining)["score"]
                clocks[hour] = dict(MYC=float(f["MYC"]),targets=score(f,available),controls=score(f,controls),
                    adjusted=score(shifted,available),omit_one=holdout,folds=f[present].to_dict())
                if key=="consensus":
                    noncycle = without_cycle(available,cycle)
                    clocks[hour]["noncycle"] = dict(n={a:len(v) for a,v in noncycle.items()},
                        raw=score(f,noncycle), adjusted=score(shifted,noncycle))
            primary[key] = dict(clocks=clocks,observed=available,matched=mapping)
        out["results"][threshold] = primary
    out["script_sha256"] = sha(Path(__file__))
    return out


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tmt",type=Path)
    cli.add_argument("annotation",type=Path)
    cli.add_argument("hallmarks",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    save(args.output,run(args.tmt,args.annotation,args.hallmarks))
