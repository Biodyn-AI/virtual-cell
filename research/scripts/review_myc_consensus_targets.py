"""Validate an acute plus stable MYC perturbation signature in an independent laboratory."""
import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from review_myc_perturbation_footprint import (
    DONORS, MYC, contrast, expression_controls, read_donors, read_receivers, score, verified,
)
from score_flat90_transfer import RESULTS, read_json, require, save, sha


ARRAY = {"GSE59145_series_matrix.txt.gz":"05b03b3837d8751de454fbd4fc0e60ee1194dbf29a98edbbb2c1c55a98c7f0ff",
         "GPL10332_platform.soft.gz":"f552778d0aa511035b62b61077f4ddaffa13c7682e9d71d34987c36203e253eb"}


def consensus_ranks(acute, stable_folds, names):
    """The weakest directional contrast limits support from the two different perturbations."""
    unique = names[~names.duplicated(keep=False)]
    ranks = {}
    for arm, sign in (("up",1),("down",-1)):
        identity = unique[unique.index.isin(acute[arm].index) & unique.isin(stable_folds.index)]
        limiting = (sign * stable_folds.loc[identity]).min(axis=1)
        limiting.index = identity.index
        estimate = pd.concat([limiting,acute[arm].loc[identity.index]],axis=1).min(axis=1)
        ranks[arm] = estimate[estimate>0].sort_index().sort_values(ascending=False,kind="stable")
    return ranks


def array_gene_contrasts(matrix, probes, pairs):
    """Collapse probe-level time-matched contrasts, including each physical replicate separately."""
    observed = matrix.loc[np.isfinite(matrix).all(axis=1)]
    probes = probes.loc[probes.index.intersection(observed.index)]
    individual = pd.DataFrame({t:matrix.loc[probes.index,t]-matrix.loc[probes.index,c] for c,t in pairs})
    aggregate = individual.mean(axis=1).groupby(probes).median()
    return aggregate, [individual[t].groupby(probes).median() for _,t in pairs]


def geo_table(path, marker, columns=None):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            if line.strip() == marker:
                return pd.read_csv(stream, sep="\t", comment="!", usecols=columns, dtype=str)
    raise ValueError(f"Missing table in {path.name}")


def summarize(values, panel):
    return {**score(values,panel), "n":{a:len(g) for a,g in panel.items()},
            "fraction_directional":{a:float((sgn*values[panel[a]]>0).mean()) for a,sgn in (("up",1),("down",-1))}}


def run(donors, gross, mclean):
    base = read_json(RESULTS/"myc_paired_rna_protein_scale.json.gz")
    acute, stable, _ = read_donors(donors)
    eligible, names, pairs, sources = read_receivers(gross,mclean,base)
    names = pd.Series(names)
    fold = pd.concat({c:np.log2(stable["MCF10A_Babe.cMyc"]/stable[c]) for c in ("MCF10A_Babe","MCF10A_Gabe")},axis=1)
    ranks = consensus_ranks(acute,fold,names)
    require(min(map(len,ranks.values())) >= 100, "Too few concordant targets")
    series_file, platform_file = [verified(donors/key, digest) for key,digest in ARRAY.items()]
    series = geo_table(series_file,"!series_matrix_table_begin").set_index("ID_REF").astype(float)
    annotation = geo_table(platform_file,"!platform_table_begin",["ID","GENE_SYMBOL","CONTROL_TYPE"]).set_index("ID")
    require(annotation.index.is_unique and series.index.is_unique, "Duplicate array features")
    probes = annotation.loc[annotation["CONTROL_TYPE"].eq("FALSE") &
                            annotation["GENE_SYMBOL"].str.fullmatch(r"[A-Za-z0-9.-]+",na=False),"GENE_SYMBOL"]
    array = {}
    for label, first in (("WT",1429403),("V394D",1429409)):
        matched = [(f"GSM{first+i}",f"GSM{first+3+i}") for i in range(3)]
        array[label] = array_gene_contrasts(series,probes,matched)
    response = {s:contrast(eligible, v) for s,v in pairs.items()}
    baseline = np.log2(eligible[[c for blocks in pairs.values() for c,_ in blocks]]).mean(axis=1)
    all_targets = {g for ranking in ranks.values() for g in ranking.index[:100]}
    output = dict(hashes={**DONORS, **ARRAY, **sources}, consensus_genes={a:len(v) for a,v in ranks.items()},
                  gene_ranks={a:v.iloc[:100].to_dict() for a,v in ranks.items()}, panels={})
    for n in (25,50,100):
        full = {a:list(v.index[:n]) for a,v in ranks.items()}
        array_panel = {a:[names[g] for g in genes if names[g] in array["WT"][0].index] for a,genes in full.items()}
        validation = {s:{"overall":summarize(effect,array_panel),
                         "per_replicate":[summarize(rep,array_panel) for rep in blocks]}
                      for s,(effect,blocks) in array.items()}
        scored = {a:[g for g in genes if g in eligible.index] for a,genes in full.items()}
        mapping = expression_controls(scored,baseline,all_targets|{MYC})
        controls = {a:[mapping[g] for g in genes] for a,genes in scored.items()}
        record = {"third_lab":validation, "array_panel":array_panel, "EGF_panel":scored,
                  "matched_controls":mapping, "EGF":{}}
        for study, effect in response.items():
            blocks = pairs[study]
            centered = pd.Series({g:effect[g]-effect[c] for g,c in mapping.items()})
            record["EGF"][study] = dict(score=summarize(effect,scored),controls=score(effect,controls),
                matched=score(centered,scored), blocks=[score(contrast(eligible,[p]),scored)["score"] for p in blocks],
                omit_pair=[score(contrast(eligible,blocks[:i]+blocks[i+1:]),scored)["score"] for i in range(3)],
                gene_log2={names[g]:float(effect[g]) for g in mapping})
        output["panels"][n] = record
    output["script_sha256"] = {p.name:sha(p) for p in (Path(__file__), Path(__file__).with_name("review_myc_perturbation_footprint.py"))}
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("donors","gross","mclean","output"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    save(args.output,run(args.donors,args.gross,args.mclean))
