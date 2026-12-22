"""Frozen late TGFbeta RNA transfer against three parallel Berkeley sham cultures."""
import argparse
import csv
import gzip
from itertools import product
from pathlib import Path
import re
from statistics import mean, median

import numpy as np

from forecast_riken_tgfb_doses import CONSENSUS_SHA, dose_gates
from forecast_tgfb_lab_consensus import FIT, rna_fold
from forecast_tgfb_smad_rna import smad_signals
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_cross_lab import geo_design


FROZEN = RESULTS/"tgfb_berkeley_eight_day_forecast.json.gz"
PLAN = RESULTS.parent/"docs/TGFB_BERKELEY_EIGHT_DAY_PLAN.md"
MATRIX = "GSE8240_series_matrix.txt.gz"
PLATFORM = "GPL3921.annot.gz"
HASHES = {MATRIX:"0a8881ec27039c7a4f638793daf3d9b6eec7512b4e3fe3f7d971ac5b1a830ea5",
          PLATFORM:"72ddaac9e503b262b8389298820eaa84dd5d520754a83cc653cc81f51d83405e",
          "Boston-audit-HGNC-complete-set.txt.gz":"3ebe03fb037508f8f0c2f9343b69a0a0976df33b9226fe4773693cd4c6e6aa39"}
# The first three are the genuinely parallel vehicle/sham specimens. There is no sham_1x array.
SAMPLES = {"GSM203992":"sham_21","GSM203990":"sham_22","GSM203988":"sham_23",
           "GSM203978":"TGFBd8_12","GSM203991":"TGFBd8_13","GSM203989":"TGFBd8_22","GSM203987":"TGFBd8_23"}


def freeze(omex):
    require(sha(FIT)==CONSENSUS_SHA, "Nine-lab calibration changed")
    correction_path=RESULTS/"tgfb_two_study_remainder_forecast.json.gz"
    native_path=RESULTS/"tgfb_lab_consensus_native_forecast.json.gz"
    registration=RESULTS/"tgfb_riken_dose_forecast.json.gz"
    base, revised, native, design = map(read_json,(FIT,correction_path,native_path,registration))
    require(sha(omex)==design["source_sha256"][omex.name],"Receptor model changed")
    gates = {step:dose_gates(smad_signals(omex,step,(0.,16.,200.)),step)[16.] for step in (1.,0.5)}
    require(abs(gates[1.] - gates[0.5]) < .001,"Unconverged receptor exposure")
    forecasts = {}
    for g,gain in base["gains"].items():
        half = base["half_minutes"][g]
        forecasts[g] = dict(constant=0.,native_saturated=native["days"]["8"][g]["native_consensus"],
            prior_saturated=base["reduced"]["8"][g],revised_saturated=revised["reduced"]["8"][g],
            prior_16pM=rna_fold(gain*gates[0.5],8*1440,half),
            revised_16pM=rna_fold(revised["gains"][g]*gates[0.5],8*1440,half))
    require(len(forecasts)==89 and revised["changed"]==["ATM","BID","TNFRSF10B","XIAP"],"Unexpected fitted genes")
    return dict(predictions=forecasts,changed=revised["changed"],remainder=base["remainder"],
                groups=SAMPLES,gate_by_grid=gates,ids=design["ids"],
                sources={p.name:sha(p) for p in (FIT,correction_path,native_path,registration,omex,PLAN,Path(__file__))})


def observed(probes, control, treated, unique_only=False):
    estimates={}
    for gene,rows in probes.items():
        # Subtract arm means per physical probeset first; a low-output gene may have multiple probesets.
        effects=[float(np.mean(v[treated])-np.mean(v[control])) for name,v in rows.items()
                 if not unique_only or re.fullmatch(r"\d+_at",name)]
        if effects:
            estimates[gene]=median(effects)
    return estimates


def summarize(values, predictions, genes):
    panel=[g for g in genes if g in values]
    require(panel,"No genes in scored panel")
    errors={kind:{g:abs(values[g]-predictions[g][kind]) for g in panel} for kind in predictions[panel[0]]}
    return dict(n=len(panel),mae={kind:mean(err.values()) for kind,err in errors.items()},
                won_by_more_than_005={kind:[g for g in panel if errors["constant"][g]-err[g]>.05]
                                      for kind,err in errors.items()})


def probe_table(path):
    with gzip.open(path,"rt") as f:
        for line in f:
            if line.startswith(("!platform_table_begin","!series_matrix_table_begin")):
                break
        else:
            raise ValueError("Missing GEO table: "+str(path))
        for row in csv.DictReader(f,delimiter="\t"):
            if next(iter(row.values())).startswith("!"):
                break
            yield row


def score(directory,hgnc,expected):
    require(sha(FROZEN)==expected,"Changed forecast seal")
    seal=read_json(FROZEN)
    paths=[directory/MATRIX,directory/PLATFORM,hgnc]
    for path in paths:
        require(sha(path)==HASHES[path.name],"Input changed: "+str(path))
    design=geo_design(paths[0])
    titles=dict(zip(design["!Sample_geo_accession"][0],design["!Sample_title"][0],strict=True))
    require(all(titles[gsm]==label for gsm,label in SAMPLES.items()) and len(titles)==15,"Unexpected original experiment")
    with gzip.open(paths[0],"rt") as stream:
        line = next(line for line in stream if line.startswith("!Sample_data_processing\t"))
        descriptions = next(csv.reader([line],delimiter="\t"))[1:]
    require(len(descriptions)==len(titles) and all("RMA" in x for x in descriptions),"Unexpected array processing")
    entrez={}
    with gzip.open(hgnc,"rt") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            gene=row["symbol"]
            if gene in seal["ids"] and row["status"]=="Approved":
                require(seal["ids"][gene]==row["ensembl_gene_id"] and row["entrez_id"] not in entrez,"Ambiguous RNA mapping")
                entrez[row["entrez_id"]]=gene
    probes={}
    for row in probe_table(paths[1]):
        name,gene_id=row["ID"],row["Gene ID"].strip()
        if gene_id in entrez and not name.endswith("_x_at") and not name.startswith("AFFX"):
            require(name not in probes,"Duplicate annotated probe")
            probes[name]=entrez[gene_id]
    grouped={}
    for row in probe_table(paths[0]):
        name=row["ID_REF"]
        if name not in probes:
            continue
        values=np.array([float(row[gsm]) for gsm in SAMPLES])
        if np.isfinite(values).all():
            grouped.setdefault(probes[name],{})[name]=values
    matrix_values=np.concatenate([v for rows in grouped.values() for v in rows.values()])
    require(np.min(matrix_values)>0 and np.max(matrix_values)<25,"Numbers outside expected log2 RMA scale")
    predictions=seal["predictions"]
    groups=dict(changed=seal["changed"],remainder=seal["remainder"],broad=list(predictions))
    def evaluate(control,treated,unique_only=False):
        effects=observed(grouped,control,treated,unique_only)
        return dict(values=effects, panels={s:summarize(effects,predictions,genes) for s,genes in groups.items()})
    control,treated=[0,1,2],[3,4,5,6]
    primary=evaluate(control,treated)
    omissions={f"{SAMPLES[list(SAMPLES)[a]]}/{SAMPLES[list(SAMPLES)[b]]}":evaluate(
        [i for i in control if i!=a],[i for i in treated if i!=b])["panels"] for a,b in product(control,treated)}
    return dict(primary=primary, experiment_two=evaluate(control,[5,6]), matched_22=evaluate([1],[5]),
                matched_23=evaluate([2],[6]),unique_probe_suffix=evaluate(control,treated,True),
                omissions=omissions, probes={g:{k:v.tolist() for k,v in rows.items()} for g,rows in grouped.items()},
                sources=HASHES,forecast_sha256=sha(FROZEN),evidence_script_sha256=sha(Path(__file__)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest="mode",required=True)
    f=modes.add_parser("freeze")
    f.add_argument("omex",type=Path)
    s=modes.add_parser("score")
    s.add_argument("source",type=Path)
    s.add_argument("hgnc",type=Path)
    s.add_argument("seal")
    args=cli.parse_args()
    if args.mode=="freeze":
        candidate=freeze(args.omex)
        if FROZEN.exists():
            # Scoring metadata checks can change after a seal. Reproduce every biological
            # input and forecast while retaining the original executable receipt.
            original=read_json(FROZEN)
            original["sources"].pop(Path(__file__).name)
            candidate["sources"].pop(Path(__file__).name)
            candidate["gate_by_grid"]={str(k):v for k,v in candidate["gate_by_grid"].items()}
            require(original==candidate,"Recomputed Berkeley forecasts differ from their seal")
        else:
            save(FROZEN,candidate)
        print(sha(FROZEN))
    else:
        save(RESULTS/"tgfb_berkeley_eight_day_transfer.json.gz",score(args.source,args.hgnc,args.seal))
