"""Compare the signed, two-gene YAP depletion replay to independent physical RNA-seq libraries."""
import argparse
import csv
import gzip
from math import isfinite, log2
from pathlib import Path
from statistics import mean

from forecast_yap_native_response import FREEZE, GENES, PLAN
from glucose_yap_rna_transfer import MARKERS, REGISTRATION
from score_dusp6_gse282654 import median_ratio_factors
from score_flat90_transfer import RESULTS, read_json, require, save, sha

FPKM_SHA="5adf96cdc01004a10499cc84f0b71da1bc66e59cea0044d0f2d00e1778ff131b"
META_SHA="a2531562315fc6f996b1454aad033805f9031477af2f61701e08088e10616db4"
LABELS=[a+b for a in ("siC","siYT") for b in "abc"]


def paired(values, factors):
    require(len(values)==len(factors)==6 and all(isfinite(v) and v>0 for v in [*values,*factors]),
            "Six positive matched measurements and normalization factors needed")
    series=[v/f for v,f in zip(values,factors)]
    return [log2(series[i+3]/series[i]) for i in range(3)]


def score(raw,digest):
    require(sha(FREEZE)==digest,"Changed prospective YAP forecast")
    forecast=read_json(FREEZE)
    require(sha(PLAN)==forecast["protocol_sha256"],"Changed registered protocol")
    path=raw/"GSE228680_4_genes_fpkm_expression.txt.gz"
    meta=raw/"GSE228680_family.soft.gz"
    require(sha(path)==FPKM_SHA and sha(meta)==META_SHA,"Changed independent RNA-seq source")
    samples={}
    with gzip.open(meta,"rt") as file:
        for line in file:
            if line.startswith("^SAMPLE ="):
                gsm=line.strip().split()[-1]
            elif line.startswith("!Sample_title ="):
                samples[gsm]=line.strip().partition(" = ")[2]
    gsms=["GSM"+str(i) for i in [7134857,7134858,7134859,7134863,7134864,7134865]]
    require([samples[id] for id in gsms]==[cond+label for cond in ("siC DMSO","siYap Taz DMSO") for label in "abc"],
            "DMSO library labeling changed")
    identities={g:(r["entrez_id"],r["accepted_symbols"]) for g,r in read_json(REGISTRATION)["identity"].items() if g in GENES}
    identities.update(MARKERS)
    gene_of={entrez:g for g,(entrez,_) in identities.items()}
    found={}
    counts={}
    with gzip.open(path,"rt") as file:
        for row in csv.DictReader(file,delimiter="\t"):
            entrez=row["gene_id"]
            require(entrez not in counts,"Ambiguous submitted gene ID in normalization")
            counts[entrez]=[float(row["count."+lib]) for lib in LABELS]
            if entrez in gene_of:
                gene=gene_of[entrez]
                require(row["gene_name"] in identities[gene][1],"Physical gene/symbol mismatch")
                found[gene]=dict(entrez=entrez,symbol=row["gene_name"],transcripts=row["transcript_id"],
                    FPKM=[float(row["FPKM."+lib]) for lib in LABELS],counts=counts[entrez])
    require(set(found)==set(identities),"Target or response control is missing")
    normalization=median_ratio_factors(list(counts.values()))
    tables={}
    predictions={k:a["RNA_log2"] for k,a in forecast["grades"]["tight"]["arms"].items()}
    for readout,factors in (("FPKM",[1.]*6),("counts",normalization)):
        observations={}
        for g,row in found.items():
            v=row[readout]
            if min(v)<=0:
                observations[g]=dict(eligible=False)
                continue
            changes=paired(v,factors)
            observations[g]=dict(eligible=True,log2=changes,mean_log2=mean(changes),
                                  leave_one_out=[mean(v for j,v in enumerate(changes) if j!=i) for i in range(3)])
        losses={}
        for arm,rows in predictions.items():
            estimates={g:x[-1] for g,x in rows.items()}
            losses[arm]=dict(mean_MAE=mean(abs(estimates[g]-observations[g]["mean_log2"]) for g in GENES),
                replicate_MAE=[mean(abs(estimates[g]-observations[g]["log2"][i]) for g in GENES) for i in range(3)],
                leave_one_out_MAE=[mean(abs(estimates[g]-observations[g]["leave_one_out"][i]) for g in GENES)
                                    for i in range(3)])
        for i in (0,1):
            losses["empirical_Enzo_"+str(i+1)]=dict(mean_MAE=mean(abs(forecast["both_training_KD_log2"][g][i]-
                                                                      observations[g]["mean_log2"]) for g in GENES))
        tables[readout]=dict(genes=observations,losses=losses)
    return dict(freeze_sha256=digest,source_sha256=FPKM_SHA,metadata_sha256=META_SHA,physical_libraries=gsms,
                table_columns=LABELS,genome_wide_count_factors=normalization,
                positive_reference_genes=sum(min(v)>0 for v in counts.values()),total_gene_rows=len(counts),
                measured=found,results=tables)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("--freeze-sha256",required=True)
    args=cli.parse_args()
    save(RESULTS/"yap_native_independent_score.json.gz",score(args.raw,args.freeze_sha256))
