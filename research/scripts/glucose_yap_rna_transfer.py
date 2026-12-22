"""Freeze glucose-withdrawal RNA predictions, then score separate 2DG and YAP/TAZ cohorts."""
import argparse
import csv
import gzip
from math import isfinite, log2
from pathlib import Path
from statistics import mean, median

from score_flat90_protocol_challenge import read_signals, select_probes
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from score_gameiro_glucose import measured

PLAN = ROOT/"docs/GLUCOSE_YAP_RNA_TRANSFER_PROTOCOL.md"
FREEZE = RESULTS/"glucose_yap_rna_transfer_freeze.json.gz"
REGISTRATION = RESULTS/"flat90_protocol_challenge_registration.json.gz"
MANE = RESULTS/"mane_sequence_audit.json"
SOURCE = "96801b4a6cbaea4a3038f4826319a11f4651dc84926de1a404ab9e73c858fe7e"
CHIP_SHA = "d7cd44352127b1e34f3a720ebea86093ef255a38f1612a85a2962b71bde8f394"
MATRICES = {"GSE59228":"2f7e9b6d551431f9978529378c9e15a96d150cffa7a5b50e4f3b3ad360a89953",
            "GSE59229":"5a8371b1623a76297b402837057c461c162bb76c8c434dd00edd62ed08b2a518"}
MARKERS = {"YAP1":("10413",["YAP1"]), "WWTR1":("25937",["WWTR1"]),
           "CCN1":("3491",["CCN1","CYR61"]), "CCN2":("1490",["CCN2","CTGF"]), "ANKRD1":("27063",["ANKRD1"])}
EXPECTED = {"GSE59228":(1430994, ["MCF10A","2DG treated MCF10A","MDA-MB-231","2DG treated MDA-MB-231"]),
            "GSE59229":(1431010, ["MCF10A cells siControl","MCF10A cells siYAP/TAZ#1","MCF10A cells siYAP/TAZ#2"])}


def development(rows, accession):
    listed = [r["transcriptID"] for r in rows]
    selected = rows if len(rows)==1 else [r for r in rows if r["transcriptID"].split(".")[0]==accession.split(".")[0]]
    out = {"source_ORFs": listed, "mane_transcript": accession, "eligible": False}
    if len(selected)!=1:
        return out
    row = selected[0]
    samples = [[float(row[f"EtOH_{t}_04hr.rna.{rep}"]) for t in ("Ctrl","NoG")] for rep in ("b2","b3")]
    require(all(isfinite(v) and v>=0 for pair in samples for v in pair),"Invalid source RNA")
    out.update(selected=row["transcriptID"],source_symbol=row["genesym"],RNA_RPKM=samples,joint_assay=measured(row))
    if min(min(pair) for pair in samples)<=0 or max(max(pair) for pair in samples)<=10:
        return out
    folds=[log2(x[1]/x[0]) for x in samples]
    stable = min(folds)>=.25 or max(folds)<=-.25
    fold = mean(folds)
    out.update(eligible=True, stable=stable, replicate_log2=folds, mean_log2=fold,
               frozen=dict(no_change=0., full=fold, half=fold/2, half_replicated=fold/2 if stable else 0.))
    return out


def chip_contrast(annotated, signals, offset):
    # Each printed replicate A–D supplies its own matched vehicle or non-targeting contrast.
    probes = {p:[values[offset+i]-values[i] for i in range(4)] for p in annotated
              if (values:=signals.get(p)) is not None and all(map(isfinite,values))}
    if not probes:
        return {"eligible":False}
    averages=[mean(v) for v in probes.values()]
    replicates=[median(v[i] for v in probes.values()) for i in range(4)]
    omitted=[median(mean(x for j,x in enumerate(v) if i!=j) for v in probes.values()) for i in range(4)]
    return dict(eligible=True,probe_contrasts_log2=probes,mean_log2=median(averages),replicate_log2=replicates,
                omitted_log2=omitted)


def study_metadata(raw, series):
    start, labels=EXPECTED[series]
    with gzip.open(raw/f"{series}_series_matrix.txt.gz","rt") as file:
        metadata={}
        for row in csv.reader(file,delimiter="\t"):
            if row==["!series_matrix_table_begin"]:
                break
            if row and row[0] in ("!Sample_geo_accession","!Sample_title","!Sample_platform_id","!Sample_data_processing"):
                metadata[row[0]]=row[1:]
    ids=metadata["!Sample_geo_accession"]
    titles=[f"{name}, biological replica {rep}" for name in labels for rep in "ABCD"]
    require(ids==[f"GSM{i}" for i in range(start,start+len(titles))] and titles==metadata["!Sample_title"] and
            metadata["!Sample_platform_id"]==["GPL570"]*len(titles) and
            all("RMA" in m for m in metadata["!Sample_data_processing"]),"Unexpected physical sample or normalization")
    ntarget=8 if series=="GSE59228" else 12
    return dict(platform="GPL570",all_sample_titles=dict(zip(ids,titles)),samples=[ids[i:i+4] for i in range(0,ntarget,4)])


def freeze(donor, platform, raw):
    require(sha(REGISTRATION)=="9f7c900dfd98e1636a323526e816adbc1b8fb00cd510af89b617c5452c3093a8"
            and sha(donor)==SOURCE and sha(platform)==CHIP_SHA,"Changed identity or development source")
    prior=read_json(REGISTRATION)
    registry=prior["identity"].copy()
    nine=read_json(RESULTS/"gameiro_glucose_nine_chain_forecast.json.gz")["genes"]
    mane={r["symbol"]:r for r in read_json(MANE)["selected_summary_rows"] if r["MANE_status"]=="MANE Select"}
    for gene in nine:
        registry.setdefault(gene,dict(entrez_id=mane[gene]["#NCBI_GeneID"].split(":")[1],accepted_symbols=[gene]))
    for g,(entrez,symbols) in MARKERS.items():
        registry[g]=dict(entrez_id=entrez,accepted_symbols=symbols)
    alias={}
    for g,idn in registry.items():
        for synonym in idn["accepted_symbols"]:
            alias.setdefault(synonym,set()).add(g)
    rows={g:[] for g in registry}
    with gzip.open(donor,"rt") as file:
        for row in csv.DictReader(file,delimiter="\t"):
            genes=alias.get(row["genesym"],set())
            if len(genes)==1:
                rows[next(iter(genes))].append(row)
    dev={g:development(r,mane.get(g,{}).get("RefSeq_nuc","")) for g,r in rows.items()}
    with gzip.open(platform,"rt") as file:
        for line in file:
            if line.strip()=="!platform_table_begin":
                break
        probes=select_probes(csv.DictReader(file,delimiter="\t"),registry,"GPL570")
    require(all(probes[g]==prior["studies"]["GSE14987"]["probes"][g] for g in prior["identity"]),
            "Changed established chip probes")
    observed_design={k:study_metadata(raw,k) for k in MATRICES}
    return dict(protocol_sha256=sha(PLAN),chip_sha256=CHIP_SHA,donor_sha256=SOURCE,matrices_sha256=MATRICES,
                previously_resolved=list(prior["identity"]),persistent=prior["targeted"],nine_chains=nine,
                mane_sha256=sha(MANE),studies=observed_design,probe_ids=probes,development=dev)


def panel_summary(rows, dev, members):
    eligible=[g for g in members if rows[g]["eligible"] and dev[g]["eligible"]]
    def estimates(fit,field,idx=None):
        measured=[rows[g][field] if idx is None else rows[g][field][idx] for g in eligible]
        discrepancies=[abs(m-dev[g]["frozen"][fit]) for g,m in zip(eligible,measured)]
        return {"MAE":mean(discrepancies),"win_count":sum(d<abs(m) for d,m in zip(discrepancies,measured))}
    output={}
    for fit in ("no_change","half_replicated","half","full"):
        output[fit]=dict(**estimates(fit,"mean_log2"),each_collection=[estimates(fit,"replicate_log2",i) for i in range(4)],
                         leave_one_collection_out=[estimates(fit,"omitted_log2",i) for i in range(4)])
    return {"n":len(eligible), "genes":eligible, "arms":output}


def score(raw,digest):
    require(sha(FREEZE)==digest,"Changed signed nutrient RNA forecast")
    frozen=read_json(FREEZE)
    require(sha(PLAN)==frozen["protocol_sha256"],"Changed nutrient trial protocol")
    probes,dev=frozen["probe_ids"],frozen["development"]
    selected={p for group in probes.values() for p in group}
    cohorts={}
    for series,design in frozen["studies"].items():
        path=raw/f"{series}_series_matrix.txt.gz"
        require(sha(path)==MATRICES[series],"Changed held RNA matrix")
        signals=read_signals(path,design,selected)
        for i,arm in enumerate((["2DG"] if series=="GSE59228" else ["siYAPTAZ_1","siYAPTAZ_2"]),1):
            rows={g:chip_contrast(ids,signals,4*i) for g,ids in probes.items()}
            cohorts[arm]=dict(genes=rows,panels={p:panel_summary(rows,dev,frozen[p])
                                                 for p in ("previously_resolved","persistent","nine_chains")})
    jointly_consistent=[]
    for g,d in dev.items():
        if not d["eligible"] or not d["stable"]:
            continue
        sign=1 if d["mean_log2"]>0 else -1
        comparisons=[a["genes"][g] for a in cohorts.values()]
        if all(c["eligible"] and sign*c["mean_log2"]>=.25 and
               sum(sign*r>0 for r in c["replicate_log2"])>=3 for c in comparisons):
            jointly_consistent.append(g)
    return dict(freeze_sha256=digest,cohorts=cohorts,all_four_conditions_concordant=sorted(jointly_consistent))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="command",required=True)
    builder=commands.add_parser("freeze")
    builder.add_argument("donor",type=Path)
    builder.add_argument("platform",type=Path)
    builder.add_argument("raw",type=Path)
    held=commands.add_parser("score")
    held.add_argument("raw",type=Path)
    held.add_argument("--freeze-sha256",required=True)
    args=cli.parse_args()
    if args.command=="freeze":
        save(FREEZE,freeze(args.donor,args.platform,args.raw))
    else:
        save(RESULTS/"glucose_yap_rna_transfer_score.json.gz",score(args.raw,args.freeze_sha256))
