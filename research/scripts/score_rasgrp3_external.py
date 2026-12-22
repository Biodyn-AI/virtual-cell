"""Check directed RASGRP3 RNA transfer from one HGF dose into two independent studies."""
import argparse
import csv
from decimal import Decimal
import gzip
import math
from pathlib import Path
import tarfile
from statistics import mean

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import binom

from score_ccne2_medium_release import groups_for
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_gupta_rna_stock import RUNS, TITLES, TIMES, guide_contrasts

GENE = "RASGRP3"
STABLE = "ENSG00000152689"
PARENT = "84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216"


def conditional_poisson(pairs):
    """Condition on each pair total; the treated sum is sufficient for the common rate ratio."""
    require(len(pairs)>0, "No paired samples")
    for x,y,fx,fy in pairs:
        require(type(x) is int and type(y) is int and min(x,y)>=0 and
                all(math.isfinite(f) and f>0 for f in (fx,fy)), "Need exact events and positive offsets")
    n = np.array([x+y for x,y,_,_ in pairs],dtype=int)
    target = sum(y for _,y,_,_ in pairs)
    total = int(n.sum())
    if total==0:
        return dict(identified=False,ratio=None,log2_ratio=None,exact_95_ratio=[0.,None],treated_total=0,total=0)
    offsets = np.log([fy/fx for _,_,fx,fy in pairs])

    def distribution(log_ratio):
        probabilities = expit(offsets+log_ratio)
        weights = np.array([1.])
        for count,p in zip(n,probabilities):
            weights = np.convolve(weights,binom.pmf(np.arange(count+1),count,p))
        return weights

    # The two tails contain the observed count. Equal-tailed inversion is conservative
    # on discrete samples and agrees with Clopper–Pearson for a single stratum.
    def inverse(function):
        return math.exp(brentq(function,-100.,100.,xtol=1e-11))
    ratio = (0. if target==0 else None if target==total else
             inverse(lambda z: float(n@expit(z+offsets))-target))
    lower = 0. if target==0 else inverse(lambda z:distribution(z)[target:].sum()-.025)
    upper = None if target==total else inverse(lambda z:distribution(z)[:target+1].sum()-.025)
    return dict(identified=True,ratio=ratio,log2_ratio=math.log2(ratio) if ratio else None,
                exact_95_ratio=[lower,upper], treated_total=target,total=total)


def errors(predictions, observed, hours):
    usable = [h for h in hours if observed[h] is not None and math.isfinite(observed[h])]
    return dict(scored=usable, mae_log2={arm:mean(abs(curve[h]-observed[h]) for h in usable) if usable else None
                                          for arm,curve in predictions.items()})


def release(directory, revised):
    old = read_json(RESULTS/"ccne2_medium_release_external_score.json.gz")
    counts_review = read_json(RESULTS/"ccne2_medium_release_featurecount_review.json.gz")
    samples = read_json(directory/"samples.json")
    archive = directory/"GSE173509_RAW.tar"
    matrix = directory/"GSE173509_GEO_raw_counts.txt.gz"
    require(sha(archive)==counts_review["source_sha256"][archive.name] and sha(matrix)==old["matrix_sha256"] and
            sha(directory/"samples.json")==old["samples_sha256"] and old["target_identities"][GENE]==[STABLE,GENE],
            "GEO count, metadata, or gene identity changed")
    with gzip.open(matrix,"rt") as stream:
        reader=csv.reader(stream,delimiter="\t")
        headers=next(reader)[2:]
        rows=[r for r in reader if r[0]==GENE]
    require(headers==old["sample_columns"] and len(rows)==1, "Unexpected release matrix")
    scales=old["factors"]["median_ratio"]
    groups=groups_for(samples,headers)
    specimens={}
    with tarfile.open(archive) as original:
        for entry in original:
            accession=entry.name.split("_")[0]
            i=counts_review["assigned_sample_counts"][accession]["column"]
            sample,=[s for s in samples if s["id"]==accession]
            require(sample["title"]=="MCF10A "+headers[i], "Accession/title mapping changed")
            with gzip.open(original.extractfile(entry),"rt") as source:
                require(source.readline().startswith("# Program:featureCounts v1.5.1"), "Unknown featureCounts source")
                source.readline()
                values=[line.rstrip().split("\t") for line in source if line.startswith(GENE+"\t")]
            require(len(values)==1 and int(values[0][5])==int(rows[0][1]) and values[0][6]==rows[0][i+2],
                    "Physical featureCounts row and merged count disagree")
            specimens[i]=dict(id=accession,title=sample["title"],raw_count=int(values[0][6]),size_factor=scales[i])
    require(len(specimens)==31,"Missing source profiles")
    baseline=dict(groups["None",0])
    contrasts={}
    for (arm,hour), group in sorted(groups.items()):
        if arm=="Palbociclib" or hour==0:
            continue
        pairs=[];signed={}
        for rep,col in sorted(group):
            ref=specimens[baseline[rep]];obs=specimens[col]
            x,y,fx,fy=ref["raw_count"],obs["raw_count"],ref["size_factor"],obs["size_factor"]
            pairs.append((x,y,fx,fy))
            sign=(y/fy>x/fx)-(y/fy<x/fx)
            signed[rep]=dict(control=ref["id"],treated=obs["id"],sign=sign,
                log2_fold=math.log2((y/fy)/(x/fx)) if x>0 and y>0 else None)
        historical=old["observed"]["median_ratio"][GENE]["release"][str(hour)]
        normalized_control=sum(x/fx for x,_,fx,_ in pairs)
        normalized_treated=sum(y/fy for _,y,_,fy in pairs)
        contrasts[hour]=dict(conditional=conditional_poisson(pairs),replicates=signed,
            matched_ratio_of_normalized_means_log2=math.log2(normalized_treated/normalized_control)
                if min(normalized_control,normalized_treated)>0 else None,
            original_group_mean_log2=historical["pooled"],original_10_read_eligible=historical["eligible"])
    native=read_json(RESULTS/"ccne2_medium_release_native_tight.json.gz")
    require(native["sbml_sha256"]==PARENT and revised["minutes"]==[60*h for h in native["hours"]], "Different complete-medium controls")
    stock=native["concentration_nM"]["60"]["1.0"][GENE]
    hours=native["hours"]
    forecasts={"native":dict(zip(hours,[math.log2(v/stock[0]) for v in stock])),
               "revised":dict(zip(hours,revised["rna_log2_vs_time_zero"][GENE])),
               "constant":dict.fromkeys(hours,0.)}
    observed={h:v["conditional"]["log2_ratio"] for h,v in contrasts.items()}
    return dict(specimens=list(specimens.values()),target_stable_id=STABLE,source_sha256=counts_review["source_sha256"],
                factor_reference_sha256=sha(RESULTS/"ccne2_medium_release_external_score.json.gz"),hours=hours,contrasts=contrasts,
                native_forecast_sha256=sha(RESULTS/"ccne2_medium_release_native_tight.json.gz"),forecasts=forecasts,
                first_3h=errors(forecasts,observed,[3]),first_3h_6h=errors(forecasts,observed,[3,6]),
                all_times=errors(forecasts,observed,hours[1:]))


def carrera(directory, revised):
    previous=read_json(RESULTS/"flat90_gupta_stock_score.json.gz")
    manifest=read_json(directory/"gene-matrix-manifest.json")
    require(manifest["accessions"]==RUNS and manifest["titles"]==TITLES and
            previous["genes"][GENE]["stable_id"]==STABLE, "Cohort or locus identity differs")
    mapping=dict(csv.reader((directory/"transcript-genes.tsv").read_text().splitlines(),delimiter="\t"))
    target={tid for tid,g in mapping.items() if g==STABLE}
    require(target and sha(directory/"transcript-genes.tsv")==read_json(directory/"index.json")["mapping_sha256"],
            "Missing RASGRP3 transcript map")
    sources={}
    for accession,title in zip(RUNS,TITLES):
        path=directory/"quant"/accession
        identity=read_json(path/"identity.json")
        require(identity["sample"]["sample_title"]==title and sha(path/"abundance.tsv")==manifest["library_abundance_sha256"][accession],
                "Original estimated reads or physical labels changed")
        with (path/"abundance.tsv").open() as stream:
            rows=[r for r in csv.DictReader(stream,delimiter="\t") if r["target_id"] in target]
        require(len(rows)==len(target) and {r["target_id"] for r in rows}==target,"Missing transcript record")
        sources[accession]=dict(title=title,estimated_counts=str(sum(Decimal(r["est_counts"]) for r in rows)),
            TPM=str(sum(Decimal(r["tpm"]) for r in rows)),quant_sha256=identity["abundance_sha256"])
    native=read_json(RESULTS/"pol2_transient_carrera.json.gz")
    require(native["sbml_sha256"]==PARENT and native["minutes"]==revised["minutes"]==TIMES,
            "Carrera full-cell parent or clock differs")
    forecasts={"native":dict(zip(TIMES,[math.log2(v) for v in native["genes"][GENE]["mature_fold"]])),
               "revised":dict(zip(TIMES,revised["rna_log2_vs_time_zero"][GENE])),"constant":dict.fromkeys(TIMES,0.)}
    scores={}
    for method,field,name in (("primary","TPM","transcript_summed_TPM.tsv.gz"),
                              ("estimated_counts","estimated_counts","estimated_fragment_counts.tsv.gz"),
                              ("unscaled_TPM","TPM","transcript_summed_TPM.tsv.gz")):
        file=directory/name
        require(sha(file)==manifest["table_sha256"][name],"Saved gene matrix identity differs")
        with gzip.open(file,"rt") as stream:
            reader=csv.reader(stream,delimiter="\t")
            require(next(reader)[1:]==RUNS,"Gene matrix column order changed")
            row,=[r for r in reader if r[0]==STABLE]
        values=[float(sources[a][field]) for a in RUNS]
        require(np.allclose(values,list(map(float,row[1:])),rtol=1e-12,atol=1e-12),"Matrix and original fractional abundances differ")
        factors=previous["summary"][method]["size_factors"]
        contrasts=guide_contrasts(values,factors)
        scores[method]={label:dict(log2_fold=curve,**errors(forecasts,dict(zip(TIMES,curve)),TIMES[1:]))
                        for label,curve in contrasts.items()}
        normalized=[v/f for v,f in zip(values,factors)]
        scores[method]["physical_signs"]={}
        for track,indices in (("NT1_rep1",(0,2,4,6)),("NT1_rep2",(1,3,5,7)),("NT2_rep1",(8,9,10,11))):
            baseline=normalized[indices[0]]
            scores[method]["physical_signs"][track]=[(normalized[i]>baseline)-(normalized[i]<baseline) for i in indices]
        # Pooling cultures gives NT1 twice the input of NT2. Keep this separate from
        # the registered equal-guide estimate, especially when one guide has a zero.
        pooled=[mean((normalized[2*i],normalized[2*i+1],normalized[8+i])) for i in range(4)]
        fold=[math.log2(v/pooled[0]) if min(v,pooled[0])>0 else None for v in pooled]
        scores[method]["pooled_cultures"]=dict(log2_fold=fold,**errors(forecasts,dict(zip(TIMES,fold)),TIMES[1:]))
    return dict(samples=sources,transcript_ids=sorted(target),original_10_fragment_eligible=previous["genes"][GENE]["eligible"],
                matrices_sha256=manifest["table_sha256"],method_sha256=sha(RESULTS/"flat90_gupta_stock_score.json.gz"),
                native_forecast_sha256=sha(RESULTS/"pol2_transient_carrera.json.gz"),forecasts=forecasts,methods=scores)


def run(release_directory,carrera_directory,frozen_digest):
    tight=RESULTS/"rasgrp3_response_tight.json.gz";standard=RESULTS/"rasgrp3_response_standard.json.gz"
    require(sha(tight)==frozen_digest,"Candidate forecast differs from the enrolled digest")
    revised=read_json(tight);other=read_json(standard)
    require(revised["sbml_sha256"]==other["sbml_sha256"] and revised["fit_sha256"]==other["fit_sha256"],"Different model revisions")
    donor=read_json(RESULTS/"chodosh_hgf_rna_score.json.gz")
    observed={d:row[GENE] for d,row in donor["primary"]["observed"].items()}
    forecasts={"constant":dict.fromkeys(observed,0.),"native":{d:row["fitted"][GENE] for d,row in donor["forecast_log2"].items()},
               "revised":{d:row[GENE][-1] for d,row in revised["HGF_four_hours"].items()}}
    physical=donor["physical_log2_expression"][GENE]
    groups=donor["primary"]["samples"]
    for d,v in observed.items():
        require(abs(v-(mean(physical[s] for s in groups[d])-mean(physical[s] for s in groups["0"])))<1e-12,
                "Chodosh physical cultures disagree with the mean")
    grade=max([abs(revised["HGF_four_hours"][d][GENE][-1]-other["HGF_four_hours"][d][GENE][-1]) for d in observed]+
        [abs(a-b) for name,scenario in revised["independent_studies"].items() for a,b in zip(
         scenario["rna_log2_vs_time_zero"][GENE],other["independent_studies"][name]["rna_log2_vs_time_zero"][GENE])])
    require(grade<1e-4,"RASGRP3 model precision check failed")
    full_medium=release(release_directory,revised["independent_studies"]["complete_medium"])
    egf=carrera(carrera_directory,revised["independent_studies"]["Carrera"])
    studies=[full_medium["all_times"],egf["methods"]["primary"]["guide_balanced"]]
    study_sizes=[len(s["scored"]) for s in studies]
    combined={arm:sum(n*s["mae_log2"][arm] for s,n in zip(studies,study_sizes) if n)/sum(study_sizes)
              for arm in forecasts} if sum(study_sizes)>0 else {}
    return dict(gene=GENE,stable_id=STABLE,tight_sha256=frozen_digest,standard_sha256=sha(standard),max_grade_error_log2=grade,
        fit_sha256=revised["fit_sha256"],sbml_sha256=revised["sbml_sha256"],
        Chodosh=dict(source_sha256=sha(RESULTS/"chodosh_hgf_rna_score.json.gz"),sample_groups=groups,physical_log2=physical,
            observed=observed,forecasts=forecasts,all_five=errors(forecasts,observed,observed),
            four_evaluation_doses=errors(forecasts,observed,[d for d in observed if d!="15"])),
        GSE173509=full_medium,Carrera=egf,
        independent_finite_clock_summary=dict(study_clock_counts=dict(zip(["GSE173509","Carrera"],study_sizes)),mae_log2=combined))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_directory",type=Path)
    parser.add_argument("carrera_directory",type=Path)
    parser.add_argument("--frozen-digest",required=True)
    args=parser.parse_args()
    save(RESULTS/"rasgrp3_one_dose_external_score.json.gz",run(args.release_directory,args.carrera_directory,args.frozen_digest))
