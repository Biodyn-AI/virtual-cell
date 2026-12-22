"""Measure repeatability of early EGF RNA using disjoint treated and control arrays."""
import argparse
from collections import defaultdict
from itertools import permutations, product
from pathlib import Path

import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_limt_egf_rna import TIMES, annotations, forecast, read_scanner, sequence_changes


def disjoint_pairs(basal, treated):
    require(len(set(basal + treated)) == 5 and len(basal) == 3 and len(treated) == 2, "Need 3 basal and 2 distinct treated cultures")
    return [(donor, target) for donor, target in permutations(product(basal,treated),2)
            if donor[0] != target[0] and donor[1] != target[1]]


def run(directory):
    controls = RESULTS/"limt_egf_raw_transfer.json.gz"
    reference = read_json(controls)
    labels,_ = annotations(directory)
    models,history = forecast()
    held_path = RESULTS/"egf_lab_held_early_rna.json.gz"
    held = read_json(held_path)["studies"]["LIMT"]["genes"]
    by_clock, arrays = defaultdict(list), {}
    for name,entry in reference["sources"].items():
        path = directory/"limt-raw"/(name+".gz")
        require(sha(path) == entry["compressed_sha256"], "Unexpected scanner input")
        arrays[name],scale = read_scanner(path,labels)
        require(scale == entry["upper_quartile"],"Loading reference changed")
        by_clock[entry["minute"]].append(name)
    complete = sorted(set.intersection(*(set(v) for v in arrays.values())))
    require(len(complete) == reference["n_common_features"],"Changed probe set")
    records = defaultdict(lambda:defaultdict(list))
    pair_index = {}
    for i,t in enumerate(TIMES[1:]):
        changes = {}
        for b,s in product(by_clock[0],by_clock[t]):
            curves = sequence_changes([(labels[p][0],labels[p][2],[arrays[b][p],arrays[s][p]]) for p in complete])
            changes[b,s] = {g:v[0] for g,v in curves.items()}
        ordered = disjoint_pairs(by_clock[0],by_clock[t])
        pair_index[t] = ordered
        for train,test in ordered:
            for g,actual in changes[test].items():
                independent = changes[train][g]
                predicted = dict(culture=independent, half_culture=.5*independent, native=models["native"][g][i],
                                 lab_held=held[g]["predicted"]["kinetic_0.5"][i], constant=0.)
                records[g][t].append(dict(observed=actual, signed_agreement=int(np.sign(independent)==np.sign(actual)),
                                           errors={k:abs(v-actual) for k,v in predicted.items()}))
    genes = {}
    for g,times in records.items():
        by_time = {}
        for t,observations in times.items():
            errors = {k:float(np.mean([v["errors"][k] for v in observations])) for k in observations[0]["errors"]}
            by_time[t] = dict(agreement=float(np.mean([v["signed_agreement"] for v in observations])),errors=errors)
        mean_errors = {k:float(np.mean([v["errors"][k] for v in by_time.values()])) for k in errors}
        genes[g] = dict(clocks=by_time,agreement=float(np.mean([v["agreement"] for v in by_time.values()])),errors=mean_errors)
    panels = {}
    for name,ids in (("all",sorted(genes)), ("historical",sorted(set(genes) & set(history)))):
        errors = {k:float(np.mean([genes[g]["errors"][k] for g in ids])) for k in genes[ids[0]]["errors"]}
        wins = {k:[g for g in ids if genes[g]["errors"][k]<genes[g]["errors"]["constant"]-1e-6] for k in errors}
        panels[name]=dict(n=len(ids),sign_agreement=float(np.mean([genes[g]["agreement"] for g in ids])),errors=errors,wins=wins)
    return dict(genes=genes,panels=panels,disjoint_pairs=pair_index,source_sha256=sha(controls),held_model_sha256=sha(held_path))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    save(RESULTS/"limt_disjoint_culture_predictability.json.gz",run(cli.parse_args().directory))
