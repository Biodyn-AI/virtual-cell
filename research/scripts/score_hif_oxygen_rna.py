"""Score held oxygen exposures and ask whether donor HIF dependence explains the single-cell genotype gap."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from forecast_hif_oxygen_rna import OUT,NAMES
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_egf_convergence import panel_score
from score_tgfb_cross_lab import geo_design
from score_tgfb_smad_rna import normalize_counts

SEAL="9fbd3652a41b753bece37b9b20b1cf28223cc6627efd42f50227c4e68394dbdf"
MATRIX="GSE111653_GilkesSalmonCounts.csv.gz"
META="GSE111653_series_matrix.txt.gz"
HASHES={MATRIX:"7afe9ff30600197eb20b1e0c2b36fe6c51ff43a31883c35b6ce074880b7ce6bf",
        META:"d95d7d022e6e7f4875f7f540b248d91efe3747d9057e1777a3cd9f99369d92c7"}


def run(directory):
    require(sha(OUT)==SEAL and all(sha(directory/k)==v for k,v in HASHES.items()),"Changed receiver or forecast")
    donor=read_json(OUT)
    forecasts={k:{} for k in ("wild_type","HIF_dependent","direct_donor")}
    for g,rec in donor["genes"].items():
        wild,mutant=(rec[k]["log2"][-1] for k in ("wt","HIF1α-mutant"))
        forecasts["wild_type"][g]=[wild]
        forecasts["HIF_dependent"][g]=[wild-mutant]
        forecasts["direct_donor"][g]=[float(np.mean(rec["wt"]["observed"][-1])) if rec["eligible"] else 0.]
    design=geo_design(directory/META)
    ids=dict(zip(design["!Sample_title"][0],design["!Sample_geo_accession"][0],strict=True))
    groups=("MCF10A","MCF-7","MCF12A","htert-HME")
    with gzip.open(directory/MATRIX,"rt") as stream:
        reader=csv.reader(stream)
        header=next(reader)
        columns=[f"{c}_{x}percent" for c in groups for x in (20,1)]
        require(all(n+"O2" in ids and header.count(n)==1 for n in columns),"Unresolved ligand identity")
        indices=[header.index(n) for n in columns]
        labels=[]
        values=[]
        for row in reader:
            labels.append(row[0])
            values.append([float(row[i]) for i in indices])
    counts=np.asarray(values)
    rows={g:labels.index(g) for g in donor["genes"] if labels.count(g)==1}
    studies={}
    for j,group in enumerate(groups):
        raw=counts[:,2*j:2*j+2]
        eligible={g:i for g,i in rows.items() if min(raw[i])>=10}
        methods={}
        for method in ("median_ratio","CPM"):
            normalized,scales=normalize_counts(raw,method)
            folds=np.log2((normalized[:,1]+.5)/(normalized[:,0]+.5))
            obs={g:[float(folds[i])] for g,i in eligible.items()}
            methods[method]=dict(eligible_counts={g:raw[i].tolist() for g,i in eligible.items()},scale=scales.tolist(),
                                 **panel_score(obs,forecasts,donor["historical"]))
        studies[group]=dict(libraries=[ids[n+"O2"] for n in columns[2*j:2*j+2]],methods=methods)
    # For target-blind genotype correction, the only inferred effect comes from independent mutant oxygen data.
    single=RESULTS/"osm_egf_timed_production_transfer.json.gz"
    cells=read_json(single)["single"]
    exposures={}
    for kind in ("all","standardized","matched_marginal"):
        scr,mut=(cells[k][kind]["genes"] for k in ("shSCR","shHIF1A"))
        common=sorted(set(scr)&set(mut))
        diff={g:[mut[g]["observed"][0]-scr[g]["observed"][0]] for g in common}
        adjusted={}
        for weight in (0.,.5,1.):
            name=f"weight_{weight}"
            adjusted[name]={g:[mut[g]["predicted"]["timed"][0]-weight*forecasts["HIF_dependent"][g][0]] for g in mut}
        interactions={k:{g:[v[0]-mut[g]["predicted"]["timed"][0]] for g,v in model.items()} for k,model in adjusted.items()}
        exposures[kind]=dict(total=panel_score({g:r["observed"] for g,r in mut.items()},adjusted,donor["historical"]),
                             interaction=panel_score(diff,interactions,donor["historical"]))
    physical={}
    for n,digest in {**NAMES,**HASHES}.items():
        s=n.split("_")[0]
        folder="matrix" if "series_matrix" in n else "suppl"
        physical[n]=dict(bytes=(directory/n).stat().st_size,sha256=digest,url=f"https://ftp.ncbi.nlm.nih.gov/geo/series/{s[:-3]}nnn/{s}/{folder}/{n}")
    return dict(studies=studies,genotype=exposures,physical_sources=physical,forecast_sha256=SEAL,single_sha256=sha(single))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    save(RESULTS/"hif_oxygen_rna_transfer.json.gz",run(cli.parse_args().directory))
