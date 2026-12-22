"""Score frozen RNA trajectories on the LIMT author's linear signals and individual Agilent arrays."""
import argparse
import csv
import gzip
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from forecast_limt_egf_rna import OUT, TIMES
from forecast_two_phase_egf import OUT as TWO_PHASE
from score_egf_convergence import panel_score
from score_flat90_transfer import REG, RESULTS, read_json, require, save, sha

SEALED = {OUT:"9cabab28ffe2e743e6592e0bcc94685efbf5745d249caf06fa8e8c19dd3fe7db",
          TWO_PHASE:"1820ccba34a97e2ae3780188126625c8516d3742768e1b53f9d90067dbccc161"}
PUBLISHED = "cb4e0ef8989dab03489484fd9123a45a5391fb5f969b9ba60009cef36b6ee95e"
DESIGN = "eb344aa1ad0f9ecdd288228f98ee17ef119269d41a69139be6e214d37aba1dd9"


def identities(row, roster):
    g = row["GeneName"]
    if row["ControlType"] != "0" or row["isValid"] != "1" or g not in roster:
        return None
    operands = row["accessions"].split("|")
    annotated = {operands[i+1] for i in range(0,len(operands)-1,2) if operands[i] == "ens"}
    return g, bool(annotated and annotated <= roster[g])


def sequence_changes(rows):
    by_sequence = defaultdict(list)
    for g, seq, signal in rows:
        signal = np.asarray(signal, float)
        if np.isfinite(signal).all() and min(signal) > 0:
            by_sequence[g, seq].append(np.log2(signal[1:]/signal[0]))
    genes = defaultdict(list)
    for (g, _), features in by_sequence.items():
        genes[g].append(np.median(features,axis=0))
    return {g:np.median(traces,axis=0).tolist() for g,traces in genes.items()}


def forecast():
    require(all(sha(p) == target for p,target in SEALED.items()), "Changed pre-outcome forecast")
    native, phases = read_json(OUT), read_json(TWO_PHASE)
    require(native["minutes"] == phases["minutes"] == TIMES, "Wrong forecast clocks")
    arms = {k:{g:v[k][1:] for g,v in native["genes"].items()} for k in ("native","pERK","sustained")}
    arms.update({k:{g:v[key][1:] for g,v in phases["genes"].items()} for k,key in
                 (("two_phase","predicted"),("early_only","pulse_only"))})
    return arms,native["historical"]


def assess(measured, arms, historical):
    score = panel_score(measured, arms, historical)
    clocks = {}
    for i,t in enumerate(TIMES[1:]):
        single = {g:[v[i]] for g,v in measured.items()}
        models = {a:{g:[v[i]] for g,v in predictions.items()} for a,predictions in arms.items()}
        clocks[t] = panel_score(single,models,historical)["panels"]
    score["clocks"] = clocks
    return score


def annotations(directory):
    path = directory/"4822-normalized.txt"
    require(sha(path) == PUBLISHED, "Changed publisher matrix")
    arms, _ = forecast()
    roster = {g: {tx.split(".")[0] for tx in r["transcripts"]} for g,r in read_json(REG)["genes"].items()
              if g in arms["native"]}
    labels, rows = {}, []
    with path.open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            identity = identities(row,roster)
            if identity:
                seq = row["Sequence"]
                feature = row["FeatureNum"]
                require(seq and feature not in labels, "Ambiguous feature number or sequence")
                labels[feature] = (*identity,seq,row["ProbeName"])
                rows.append((*identity,seq,[float(row[f"EGF {t} min"]) for t in TIMES]))
    return labels, rows


def processed(directory):
    _,rows = annotations(directory)
    arms, history = forecast()
    output = {}
    for label,strict,threshold in (("primary",True,0),("intensity_50",True,50),("intensity_100",True,100),
                                  ("gene_symbol",False,0)):
        picked = [(g,seq,values) for g,matches,seq,values in rows if (matches or not strict) and values[0] >= threshold]
        output[label] = assess(sequence_changes(picked),arms,history)
    return dict(scores=output, matrix_sha256=PUBLISHED)


def read_scanner(path, labels):
    selected, normalization = {}, []
    with gzip.open(path,"rt") as stream:
        rows = csv.reader(stream,delimiter="\t")
        header = next(row for row in rows if row and row[0] == "FEATURES")
        ix = {k:header.index(k) for k in ("FeatureNum","ControlType","ProbeName","Sequence","gProcessedSignal","gIsSaturated","gIsFeatNonUnifOL")}
        for row in rows:
            if row[0] != "DATA":
                continue
            if any(row[ix[k]] != "0" for k in ("ControlType","gIsSaturated","gIsFeatNonUnifOL")):
                continue
            intensity = float(row[ix["gProcessedSignal"]])
            if not np.isfinite(intensity) or intensity <= 0:
                continue
            normalization.append(intensity)
            feature = row[ix["FeatureNum"]]
            if feature in labels and labels[feature][1]:
                g,_,seq,probe = labels[feature]
                require(row[ix["Sequence"]] == seq and row[ix["ProbeName"]] == probe and feature not in selected,
                        "Raw and published probe identities do not agree")
                selected[feature] = intensity
    scale = float(np.quantile(normalization,.75))
    return {p:v/scale for p,v in selected.items()}, scale


def raw(directory):
    labels,_ = annotations(directory)
    arms,history = forecast()
    sdrf = directory/"4822.sdrf"
    require(sha(sdrf) == DESIGN,"Wrong sample design")
    libraries, by_time, sources = {}, defaultdict(list), {}
    with sdrf.open() as stream:
        for sample in csv.DictReader(stream,delimiter="\t"):
            clock = int(sample["Factor Value[sampling time point]"])
            name = sample["Array Data File"]
            path = directory/"limt-raw"/(name+".gz")
            require(clock in TIMES and sample["Array Design REF"] == "A-MEXP-2102" and name not in libraries,
                    "Invalid or duplicate raw array")
            libraries[name],scale = read_scanner(path,labels)
            with gzip.open(path,"rb") as source:
                digest = sha256()
                for chunk in iter(lambda:source.read(1024*1024),b""):
                    digest.update(chunk)
            sources[name] = dict(minute=clock, upper_quartile=scale,
                                 native_sha256=digest.hexdigest(), compressed_sha256=sha(path))
            by_time[clock].append(name)
    require([len(by_time[t]) for t in TIMES] == [3,2,2,2,2,2,2], "Wrong raw sample count")
    complete = set.intersection(*(set(v) for v in libraries.values()))
    rows = [(labels[p][0],labels[p][2],[np.mean([libraries[s][p] for s in by_time[t]]) for t in TIMES]) for p in sorted(complete)]
    overall = assess(sequence_changes(rows),arms,history)
    individual = {}
    for i,t in enumerate(TIMES[1:]):
        models = {a:{g:[v[i]] for g,v in predictions.items()} for a,predictions in arms.items()}
        for baseline in by_time[0]:
            for treated in by_time[t]:
                paired = [(labels[p][0],labels[p][2],[libraries[baseline][p],libraries[treated][p]]) for p in sorted(complete)]
                individual[baseline + "/" + treated] = dict(minute=t,panels=panel_score(sequence_changes(paired),models,history)["panels"])
    return dict(summary=overall, individual_array_pairs=individual, n_common_features=len(complete),
                sdrf_sha256=DESIGN, sources=sources)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("mode",choices=("published","raw"))
    args = cli.parse_args()
    body = processed(args.directory) if args.mode == "published" else raw(args.directory)
    save(RESULTS/f"limt_egf_{args.mode}_transfer.json.gz", dict(forecasts={p.name:v for p,v in SEALED.items()}, **body))
