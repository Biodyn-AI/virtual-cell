"""Study 675. Isolated score-side reference from the class-I HeLa table."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


GRAPH = "49c295c23d778fc5cb3047f2091a83cd6110a1e323f418d0c2d72270dde8e4f1"
FORECAST = "ff5bd95c94fa2a9d72d1276ad28017ca7ad56227c65f563283dcc2b80dd2268b"
PLAN = "287780976ebdbe1aa33aa2c24fe7f2dcf6ab8be5d0c3fa9f4a7e99b8120acd65"
ASSESSMENT = "5519fdf670af1fc654c022098d683dd40b09df8a1413b22c38a7d0bac6850d3c"
PREFLIGHT = "e521afea29a83927e074b779748e8e02186160612d45e2f3e695c86a82ffd10c"
HEADER = "7b14b4cce99aca68c79be91aef166fc26500e69fef349a810b6888450baf61ea"
MISSING = {"", "na", "nan", "n/a", "null", "filtered"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder, assessment, pin):
    if pin != ASSESSMENT or digest(assessment) != pin:
        raise ValueError("Unverified assessment plan")
    if digest(assessment.with_name("preflight.json")) != PREFLIGHT:
        raise ValueError("Unverified assessment preflight")
    if digest(folder/"plan.md") != PLAN or digest(folder/"fields.json") != HEADER:
        raise ValueError("Unverified reference plan or header")
    graph = folder.parent/"2026-12-18-systems-phosphosites"/"issued"
    forecast = folder.parent/"2026-12-18-systems-catalyst"/"issued"/"issued.json"
    if digest(forecast) != FORECAST or digest(graph/"issued.json") != GRAPH:
        raise ValueError("Unverified forecasts or human graph")
    if digest(graph/"graph.npz") != json.loads((graph/"issued.json").read_text())["files"]["graph.npz"]:
        raise ValueError("Unverified graph file")
    return graph/"graph.npz"


def tokens(raw):
    return {s.strip() for s in raw.split(";") if s.strip()}


def extract(stream, fields, graph):
    """Match unambiguous canonical sites before decoding any intensities."""
    table = csv.DictReader(stream, delimiter="\t")
    if table.fieldnames != fields or len(set(fields)) != len(fields):
        raise ValueError("Unexpected Spectronaut header")
    if not all("_EGF_" in s for s in fields[:3]) or not all("_untreat_" in s for s in fields[3:6]):
        raise ValueError("Unregistered conditions")
    genes = graph["genes"][graph["substrate_gene"]]
    keys = list(zip(graph["accession"], graph["residue"], graph["position"], strict=True))
    site = {key: i for i, key in enumerate(keys)}
    if len(keys) != len(site):
        raise ValueError("Duplicate reference sites")
    totals = np.zeros((6, len(keys)))
    counted = set()
    reasons = Counter(included_forms=0)
    for row in table:
        decoys = tokens(row["EG.IsDecoy"].lower())
        if not decoys or decoys - {"false", "0"}:
            reasons["decoy_or_unknown"] += 1
            continue
        accessions = tokens(row["PG.UniProtIds"])
        key = re.fullmatch(r"([^;]+)_([STY])([1-9]\d*)_M?([123])", row["PTM_collapse_key"])
        if len(accessions) != 1 or key is None:
            reasons["ambiguous_or_unrecognized"] += 1
            continue
        accession, = accessions
        label, residue, position, multiplicity = key.groups()
        j = site.get((accession, residue, int(position)))
        if j is None:
            reasons["outside_graph"] += 1
            continue
        if label not in {accession, genes[j]} and tokens(row["PG.Genes"]) != {label}:
            reasons["identity_conflict"] += 1
            continue
        loc = tokens(row["PTM_localization"])
        if not loc or not all(.75 <= float(x) <= 1 for x in loc):
            reasons["not_class_I"] += 1
            continue
        if (j, multiplicity) in counted:
            raise ValueError("Duplicate site and phosphorylation multiplicity")
        counted.add((j, multiplicity))
        reasons["included_forms"] += 1
        for k, run in enumerate(fields[:6]):
            raw = row[run].strip()
            if raw.lower() in MISSING:
                continue
            value = float(raw)
            if value < 0 or not np.isfinite(value):
                raise ValueError("Unexpected non-linear or invalid intensity")
            totals[k, j] += value
    totals[totals == 0] = np.nan
    return totals, dict(reasons)


def packet(matrix, graph):
    """Report unpaired condition contrasts, keeping the six leave-run-out masks fixed."""
    observed = np.isfinite(matrix)
    a, b = observed[:3].sum(0), observed[3:].sum(0)
    primary, strict = (a >= 2) & (b >= 2), (a == 3) & (b == 3)
    if not primary.any():
        raise ValueError("Empty primary panel. Check notation, decoy flags and site scale")
    n = len(primary)
    log = np.log2(matrix)

    def contrast(x, mask, ratio=False):
        y = np.full((n, 1), np.nan)
        egf, water = np.nanmean(x[:3, mask], axis=0), np.nanmean(x[3:, mask], axis=0)
        y[mask, 0] = np.log2(egf/water) if ratio else egf-water
        return y

    centered = np.full((n, 1), np.nan)
    by_run = np.full((6, n, 1), np.nan)
    if strict.any():
        centered = contrast(log - np.median(log[:, strict], axis=1, keepdims=True), primary)
        for k in range(6):
            remaining = log.copy()
            remaining[k] = np.nan
            by_run[k] = contrast(remaining, strict)
    channel = [f"{a}_{r}{p}" for a, r, p in zip(graph["accession"], graph["residue"],
                                                 graph["position"], strict=True)]
    return dict(site1=np.arange(n), site2=np.full(n, -1), minutes=np.array([10]),
                gene=graph["genes"][graph["substrate_gene"]], channel=np.array(channel),
                intensities=matrix, n_egf=a, n_water=b, complete=primary,
                log2fc=contrast(log, primary), strict=contrast(log, strict),
                pooled=contrast(matrix, primary, ratio=True), centered=centered, by_run=by_run)


def run(folder):
    assessment = folder.parent/"2026-12-18-systems-catalyst-transfer"/"plan.md"
    graph_path = verify(folder, assessment, ASSESSMENT)
    source = folder/"private"/"HeLa_075.txt"
    fields = json.loads((folder/"fields.json").read_text())
    with np.load(graph_path, allow_pickle=False) as g:
        graph = {k: g[k] for k in ("accession", "residue", "position", "genes", "substrate_gene")}
    csv.field_size_limit(2**24)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        matrix, counts = extract(stream, fields, graph)
    arrays = packet(matrix, graph)
    out = folder/"score_only"
    with (out/"HeLa.npz").open("xb") as f:
        np.savez_compressed(f, run_order=np.array(fields[:6]), **arrays)
    eligible = arrays["complete"]
    coverage = dict(mapped=int(np.isfinite(matrix).any(0).sum()), primary=int(eligible.sum()),
                    strict=int(np.isfinite(arrays["strict"]).sum()),
                    substrates=len(set(arrays["gene"][eligible])),
                    residues={r: int((eligible & (graph["residue"] == r)).sum()) for r in "STY"},
                    by_run_observed=np.isfinite(matrix).sum(1).tolist(), rows=counts)
    receipt = dict(study=675, graph=GRAPH, prediction=FORECAST, plan=PLAN, assessment=ASSESSMENT,
                   preflight=PREFLIGHT, code=digest(Path(__file__)), header=HEADER, coverage=coverage,
                   source="PXD034128 Spectronaut v16 class-I site collapse", table=digest(source),
                   files={"HeLa.npz": digest(out/"HeLa.npz")})
    with (out/"reference.json").open("x") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
