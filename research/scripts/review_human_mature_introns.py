"""Compare late intron recovery with exon recovery at fixed gene identity and sampling labels."""
import argparse
import csv
from math import isfinite, sqrt
from pathlib import Path
from statistics import median

from fit_human_mature_rna_chase import FIT
from fit_human_rna_cohort_decay import STANDARDS, identities, spike_ratio
from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha

PLAN=ROOT/"docs/HUMAN_MATURE_RNA_INTRON_DIAGNOSTIC.md"


def paired_features(exon,intron,samples):
    row=dict(exon_counts=exon,intron_counts=intron)
    if not all(n is not None and isfinite(n) and n>0 for n in [*exon,*intron]):
        return row
    row["min_reads"]=min(exon+intron)
    row["spikes"]={s:dict(exon=spike_ratio(exon,samples,s),intron=spike_ratio(intron,samples,s)) for s in STANDARDS}
    row["density_fraction_by_replicate"]=[(intron[i+2]/exon[i+2])/(intron[i]/exon[i]) for i in (0,1)]
    return row


def group_summary(rows,roster,threshold):
    observed=[rows[g] for g in roster if rows[g].get("min_reads",0)>=threshold]
    med=lambda values:median(values) if values else None
    all_decline=sum(all(q<1 for r in v["spikes"].values() for q in r["intron"][1]) for v in observed)
    paired={}
    for spike in STANDARDS:
        paired[spike]=[]
        for i in (0,1):
            fractions=[(r["spikes"][spike]["exon"][1][i],r["spikes"][spike]["intron"][1][i]) for r in observed]
            paired[spike].append(dict(median_exon_fraction=med([x for x,_ in fractions]),
                median_intron_fraction=med([y for _,y in fractions]),exon_nondeclining=sum(x>=1 for x,_ in fractions),
                exon_nondeclining_intron_declining=sum(x>=1 and y<1 for x,y in fractions)))
    pooled={feature:med([sqrt(v["spikes"][STANDARDS[0]][feature][0]*v["spikes"][STANDARDS[1]][feature][0])
                        for v in observed]) for feature in ("exon","intron")}
    return dict(n=len(observed),all_four_spike_replicate_intron_declines=all_decline,
        median_pooled_fractions=pooled,replicates=paired,
        median_intron_to_exon_fraction=[med([v["density_fraction_by_replicate"][i] for v in observed]) for i in (0,1)])


def review(folder):
    fit=read_json(FIT)
    accepted,targets,_=identities()
    rows={g:[] for g in targets}
    for sample in fit["samples"]:
        path=folder/(sample["feature"]+".tsv")
        require(sha(path)==sample["sha256"],"Changed source table")
        genes={}
        with path.open() as stream:
            for record in csv.reader(stream,delimiter="\t"):
                if record[7] not in ("exon_sense","intron_sense"):
                    continue
                accession,_,symbol=record[3].partition("/")
                identifier=accession.partition(".")[0]
                if identifier not in accepted:
                    continue
                gene,aliases=accepted[identifier]
                if gene not in rows or symbol not in aliases:
                    continue
                entry=genes.setdefault(gene,{})
                feature=record[7]
                require(feature not in entry and len(record)==13,"Ambiguous labeled feature")
                count,bases=float(record[10]),int(record[9])
                require(isfinite(count) and count>=0 and bases>0,"Invalid labeled feature counts or bases")
                entry[feature]=dict(count=count,bases=bases,row_id=record[3])
        for g in rows:
            rows[g].append(genes.get(g,{}))
    evidence={}
    for gene,library_rows in rows.items():
        counts={}
        bases={}
        for feature in ("exon_sense","intron_sense"):
            features=[s.get(feature) for s in library_rows]
            require(len({(f["row_id"],f["bases"]) for f in features if f})<=1,"Inconsistent feature identity")
            counts[feature]=[f["count"] if f else None for f in features]
            bases[feature]=next((f["bases"] for f in features if f),None)
        require(counts["exon_sense"]==[v["count"] if v else None for v in fit["genes"][gene]["source_rows"]],
                "Exonic input changed")
        features=paired_features(counts["exon_sense"],counts["intron_sense"],fit["samples"])
        reason=fit["genes"][gene].get("reason","eligible")
        evidence[gene]=dict(exon_group=reason,feature_bases=bases,**features)
    groups={"all":sorted(evidence)}
    for gene,r in evidence.items():
        groups.setdefault(r["exon_group"],[]).append(gene)
    return dict(fit_sha256=sha(FIT),plan_sha256=sha(PLAN),source_tables={s["feature"]:s["sha256"] for s in fit["samples"]},
        groups={str(minimum):{g:group_summary(evidence,genes,minimum) for g,genes in groups.items()}
                for minimum in (10,1)},genes=evidence)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    save(RESULTS/"human_mature_rna_intron_review.json.gz",review(cli.parse_args().folder))
