"""Read the two matched non-transformed RNA/footprint collections after the glucose model freeze."""
import argparse
import csv
import gzip
from math import isfinite, log2
from pathlib import Path
from statistics import mean

from forecast_gameiro_glucose import FREEZE, PLAN
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def measured(row):
    observed={}
    all_values=[]
    for rep in ("b2","b3"):
        paired={}
        for assay in ("rna","ribo"):
            pair=[float(row[f"EtOH_{t}_04hr.{assay}.{rep}"]) for t in ("Ctrl","NoG")]
            require(all(isfinite(x) and x>=0 for x in pair),"Nonfinite or negative published RPKM")
            all_values.extend(pair)
            paired[assay]=pair
        observed[rep]=paired
    output=dict(raw_RPKM=observed,eligible=False,positive=min(all_values)>0)
    if not output["positive"]:
        return output
    folds={}
    for rep,signals in observed.items():
        rna,ribo=(log2(b/a) for a,b in (signals["rna"],signals["ribo"]))
        folds[rep]=dict(RNA=rna,occupancy=ribo,relative_TE=ribo-rna)
    output.update(eligible=max(all_values)>10,replicate_log2=folds,
        mean_log2={key:mean(v[key] for v in folds.values()) for key in folds["b2"]})
    return output


def score(source,frozen_digest):
    require(sha(FREEZE)==frozen_digest and sha(source)=="96801b4a6cbaea4a3038f4826319a11f4651dc84926de1a404ab9e73c858fe7e",
            "Changed forecast or source ORF table")
    forecast=read_json(FREEZE)
    require(forecast["plan_sha256"]==sha(PLAN),"Glucose contrast registration changed")
    genes=forecast["genes"]
    mane_path=RESULTS/"mane_sequence_audit.json"
    mane={r["symbol"]:r["RefSeq_nuc"].partition(".")[0] for r in read_json(mane_path)["selected_summary_rows"]
          if r["symbol"] in genes and r["MANE_status"]=="MANE Select"}
    source_rows={g:[] for g in genes}
    with gzip.open(source,"rt") as stream:
        for r in csv.DictReader(stream,delimiter="\t"):
            if r["genesym"] in source_rows:
                source_rows[r["genesym"]].append(r)
    outcomes={}
    for g,found in source_rows.items():
        listed=[r["transcriptID"] for r in found]
        selected=found if len(found)==1 else [r for r in found if r["transcriptID"].partition(".")[0]==mane.get(g)]
        identity=dict(source_transcripts=listed,mane= mane.get(g))
        if len(selected)!=1:
            outcomes[g]=dict(eligible=False,positive=False,reason="absent or ambiguous ORF",**identity)
            continue
        row=selected[0]
        outcomes[g]=dict(**identity,selected=row["transcriptID"],same_mane_accession=row["transcriptID"].partition(".")[0]==mane.get(g),
                         coding_region_nt=int(row["len"]),**measured(row))
    summaries={}
    for cutoff in ("eligible","positive"):
        subset={g:r for g,r in outcomes.items() if r[cutoff]}
        summary={}
        for readout,model_name in (("RNA","RNA"),("occupancy","gross_birth"),("relative_TE","birth_per_RNA")):
            signed={g:r["mean_log2"][readout] for g,r in subset.items()}
            repeat_direction={g:[r["replicate_log2"][i][readout] for i in ("b2","b3")] for g,r in subset.items()}
            losses=[abs(x-forecast["requested_contrasts_log2"][g][model_name]) for g,x in signed.items()]
            summary[readout]=dict(n=len(subset),model_MAE_log2=mean(losses) if losses else None,
                both_increase=sorted(g for g,(a,b) in repeat_direction.items() if min(a,b)>0),
                both_decrease=sorted(g for g,(a,b) in repeat_direction.items() if max(a,b)<0),
                both_above_half_log2=sorted(g for g,(a,b) in repeat_direction.items() if min(a,b)>.5 or max(a,b)<-.5))
        summaries[cutoff]=summary
    return dict(forecast_sha256=frozen_digest,table_sha256=sha(source),mane_sha256=sha(mane_path),
                genes=outcomes,summaries=summaries)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("table",type=Path)
    cli.add_argument("--forecast-sha256",required=True)
    args=cli.parse_args()
    save(RESULTS/"gameiro_glucose_ribosome_challenge.json.gz",score(args.table,args.forecast_sha256))
