"""Score frozen paired EGF/TGFβ predictions against time-matched human MCF10A cultures."""
import argparse
import csv
import gzip
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from score_dusp6_gse152409 import GENE, TRANSCRIPTS
from score_flat90_transfer import RESULTS, REG, read_json, require, save, sha
from score_myc_late_rna import MYC, REFS
from score_tgfb_cross_lab import geo_design
from score_tgfb_smad_rna import SEALED, SEAL, normalize_counts

CONFIRMED = ["APAF1","ATR","BRCA2","CCNE2","CFLAR","MCL1","MDM2","NRAS","PLCG1","PRKCA","SKP2","TNFRSF10B","TSC2"]


def contrasts(log_amount):
    paired = {"both_vs_EGF": log_amount["both"] - log_amount["EGF"],
              "both_vs_PBS": log_amount["both"] - log_amount["PBS"]}
    if "TGFB" in log_amount:
        paired["TGFB_vs_PBS"] = log_amount["TGFB"] - log_amount["PBS"]
        paired["interaction"] = paired["both_vs_EGF"] - paired["TGFB_vs_PBS"]
    return paired


def compare_targets(measured, predicted, panel):
    chosen = sorted(set(measured) & set(panel))
    require(chosen and set(chosen) <= set(predicted), "Missing required gene forecast")
    error = {}
    for g in chosen:
        actual = float(np.mean(measured[g]))
        error[g] = dict(observed=actual, predicted=float(predicted[g]), gain=abs(actual)-abs(actual-predicted[g]))
    return dict(count=len(chosen), genes=error, constant_mae=float(np.mean([abs(v["observed"]) for v in error.values()])),
                model_mae=float(np.mean([abs(v["predicted"]-v["observed"]) for v in error.values()])),
                wins=[g for g,v in error.items() if v["gain"] > 1e-6],
                wins_above_005=[g for g,v in error.items() if v["gain"] > .05])


def mclean(directory, roster, *, source_arms=None):
    path = directory / "mclean-counts.csv.gz"
    require(sha(path) == "6a50e3f9decd4ad292058b71e17f6735d473aa13a1af731518237e751cda384b", "Wrong McLean counts")
    symbol = {v["id"].split(".")[0]: g for g, v in roster.items()}
    names = source_arms or {"both":"EGF_TGFB","PBS":"PBS","EGF":"EGF","TGFB":"TGFB"}
    require(set(names) == {"both","PBS","EGF","TGFB"} and len(set(names.values())) == 4,
            "Need four distinct source treatments for the factorial comparison")
    entries, counts = {}, []
    with gzip.open(path, "rt") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        columns = {}
        for group, token in names.items():
            for block in (1,2,3):
                matches = [i for i, name in enumerate(header) if re.fullmatch(f"RNA200630LH_{block}_{token}_S[0-9]+", name)]
                require(len(matches) == 1, "Ambiguous physical treatment")
                columns[group, block] = matches[0]
        order = list(columns)
        for row in rows:
            g = symbol.get(row[0])
            if g:
                require(g not in entries and row[1] == g, "Duplicated or relabeled gene")
                entries[g] = len(counts)
            counts.append([float(row[columns[key]]) for key in order])
    counts = np.array(counts)
    indices = {g: i for g, i in entries.items() if min(counts[i, order.index(("PBS", b))] for b in (1,2,3)) >= 10}
    outcomes = {}
    for method in ("median_ratio","CPM"):
        normalized, factors = normalize_counts(counts, method)
        logs = np.log2(normalized + .5)
        measured = defaultdict(dict)
        for gene, i in indices.items():
            arms = {group: np.array([logs[i, order.index((group,b))] for b in (1,2,3)]) for group in names}
            for contrast, values in contrasts(arms).items():
                measured[contrast][gene] = values.tolist()
        outcomes[method] = dict(measured=measured, size_factors=factors.tolist())
    return outcomes, dict(file_sha256=sha(path), columns=[header[columns[k]] for k in order])


def gross_rna_tpm(path, registered):
    seen = defaultdict(dict)
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            tags = row["target_id"].split("|")
            allele = registered.get(tags[1].split(".")[0])
            if allele and tags[0] in allele[1]:
                g = allele[0]
                require(tags[0] not in seen[g] and tags[5] == g, "Ambiguous source transcript")
                seen[g][tags[0]] = float(row["tpm"])
    require(all(set(seen[g]) == transcripts for g, transcripts in registered.values()), "Incomplete Gross transcript set")
    return {g: sum(values.values()) for g, values in seen.items()}


def gross(directory, roster):
    design = geo_design(directory / "gross-metadata.gz")
    enrolled = dict(zip(design["!Sample_geo_accession"][0], design["!Sample_title"][0], strict=True))
    registered = {v["id"].split(".")[0]: (g, set(v["transcripts"])) for g,v in roster.items()}
    libraries, sources = {}, {}
    for path in sorted((directory / "gross-24h").glob("GSM*.tsv.gz")):
        gsm = path.name.split("_")[0]
        match = re.fullmatch(r"(PBS|EGF|TGFB)_24_C1_([ABC])_RNAseq", enrolled[gsm])
        require(match is not None, "Unexpected Gross source or clock")
        key = ("both" if match[1] == "TGFB" else match[1], match[2])
        require(key not in libraries, "Repeated Gross collection")
        libraries[key] = gross_rna_tpm(path, registered)
        sources[gsm] = dict(sha256=sha(path), arm=key[0], block=key[1])
    require(len(libraries) == 9, "Need three Gross collections per arm")
    measured = defaultdict(dict)
    for gene in roster:
        arms = {group: np.array([libraries[group, b][gene] for b in "ABC"]) for group in ("PBS","EGF","both")}
        if min(arms["PBS"]) >= 1.:
            for contrast, values in contrasts({k: np.log2(v + .1) for k, v in arms.items()}).items():
                measured[contrast][gene] = values.tolist()
    return {"TPM":dict(measured=measured)}, sources


def model_contrasts(output, genes, dose):
    arms = {"PBS":"EGF_0_TGFB_0","EGF":"EGF_1.56_TGFB_0","TGFB":f"EGF_0_TGFB_{dose}","both":f"EGF_1.56_TGFB_{dose}"}
    predicted = defaultdict(dict)
    for g in genes:
        values = {a: float(np.log2(output["arms"][name]["rna_nM"][g][-1])) for a, name in arms.items()}
        for comparison, change in contrasts(values).items():
            predicted[comparison][g] = change
    return predicted


def run(directory, seal):
    require(sha(SEALED) == SEAL, "SMAD donor roster changed")
    donor = read_json(SEALED)
    registry = read_json(REG)["genes"]
    roster = {g: registry[g] for g in donor["genes"]}
    roster.update(MYC=dict(id=MYC, transcripts=list(REFS)), DUSP6=dict(id=GENE, transcripts=list(TRANSCRIPTS)))
    models = {}
    for variant in ("direct","delayed"):
        path = RESULTS / f"tgfb_egf_matched_{variant}_tight.json.gz"
        require(sha(path) == seal[path.name], "Changed frozen intact-cell forecast")
        document = read_json(path)
        require(document["conditioning_minutes"] == 1080 and document["minutes"] == [0.,60.,1440.], "Wrong preparation")
        models[variant] = {dose: model_contrasts(document, roster, dose) for dose in (400,500)}
    studies = {}
    panels = {"all":list(donor["genes"]), "historical":donor["historical"], "prior_three_lab":CONFIRMED,
              "MYC":["MYC"], "DUSP6":["DUSP6"]}
    for name, (methods, evidence) in [("Gross",gross(directory, roster)),("McLean",mclean(directory, roster))]:
        scored = {}
        for method, response in methods.items():
            checks = {}
            for comparison, observed in response["measured"].items():
                checks[comparison] = {arm: {str(dose):{p:compare_targets(observed, predicted[comparison], ids)
                    for p,ids in panels.items()} for dose, predicted in alternatives.items()} for arm,alternatives in models.items()}
            scored[method] = dict(scores=checks, **response)
        studies[name] = dict(methods=scored, evidence=evidence)
    return dict(studies=studies, forecast_sha256=seal, prior_three_lab=CONFIRMED)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("seal",type=Path)
    args = cli.parse_args()
    save(RESULTS/"tgfb_egf_matched_rna_score.json.gz",run(args.directory,read_json(args.seal)))
