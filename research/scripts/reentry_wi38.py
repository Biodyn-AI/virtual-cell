"""Validate RNA forecasts against an independent WI-38 serum stimulation experiment."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import re
import tarfile

import numpy as np
from scipy.optimize import lsq_linear

from phase_clock_transfer import write_json
from reentry_context import async_methods, receiver, train
from reentry_expression import GRID, SENTINELS, digest, interpolate, read_json
from score_reentry_expression import summarize

HOURS = np.array([3., 6.])
AMPLITUDES = (.25, .5, .75, 1.)
# Original raw-source inventory recorded at freeze time. Additional recovery
# documentation or other experiments placed alongside it must not change the seal.
ARCHIVE = ("chang-index", "chang-matrix.gz", "chang-platform.gz", "dermal-GSE104616_series_matrix.txt.gz",
           "fan-counts.gz", "GPL11532.annot.gz", "GPL2670.annot.gz", "GPL3279.annot.gz", "hgnc.tsv",
           "iyer-GSE3901_series_matrix.txt.gz", "ly-basal.tgz", "waters-matrix.gz", "waters-platform.gz",
           "waters-s3", "waters.xml", "wi38-counts.tar", "wi38-meta.gz", "xlrd-2.0.2-py2.py3-none-any.whl")


def log_abundance(quiescent, samples):
    """Apply the same reference to every column, independent of the other target samples."""
    positive = (quiescent > 0).all(axis=1)
    reference = np.exp(np.log(quiescent[positive]).mean(axis=1))
    scaled = []
    for counts in samples.T:
        keep = counts[positive] > 0
        if not np.any(keep):
            raise ValueError("Library has no positive counts in the reference")
        factor = np.median(counts[positive][keep] / reference[keep])
        scaled.append(np.log2(counts / factor + 1.))
    return np.stack(scaled, axis=1)


def read_counts(raw, states):
    libraries = {}
    with tarfile.open(raw / "wi38-counts.tar") as archive:
        for item in archive:
            match = re.fullmatch(r"GSM\d+_KVP_\d+_(A|Q|3hR|6hR)_rep([12])_gene_counts.txt.gz", item.name)
            if not match or match[1] not in states:
                continue
            key = (match[1], int(match[2]))
            if key in libraries:
                raise ValueError("Duplicated biological library")
            with gzip.open(archive.extractfile(item), "rt") as stream:
                gene_counts = {}
                for label, value in csv.reader(stream, delimiter="\t"):
                    if label.startswith("ENSG"):
                        if label in gene_counts or int(value) < 0:
                            raise ValueError("Invalid Ensembl count")
                        gene_counts[label] = int(value)
            libraries[key] = gene_counts
    expected = [(condition, rep) for condition in states for rep in (1, 2)]
    if set(libraries) != set(expected):
        raise ValueError("RNA-seq libraries differ from the enrolled design")
    ids = sorted(libraries["Q", 1])
    if any(set(ids) != counts.keys() for counts in libraries.values()):
        raise ValueError("Inconsistent feature identifiers")
    counts = {s: np.array([[libraries[s, i][label] for i in (1, 2)] for label in ids]) for s in states}
    symbols = defaultdict(set)
    with gzip.open(raw / "hgnc.tsv", "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["status"] == "Approved" and row["ensembl_gene_id"]:
                symbols[row["ensembl_gene_id"]].add(row["symbol"])
    gene_rows = defaultdict(list)
    for i, label in enumerate(ids):
        mapped = symbols.get(label.split(".")[0], set())
        if len(mapped) == 1:
            gene_rows[next(iter(mapped))].append(i)
    kept = {g: indices[0] for g, indices in gene_rows.items()
            if len(indices) == 1 and np.min(counts["Q"][indices[0]]) >= 10}
    norm = {s: log_abundance(counts["Q"], values) for s, values in counts.items()}
    baseline = norm["Q"].mean(axis=1, keepdims=True)
    return {s: {g: values[i] - baseline[i] for g, i in kept.items()} for s, values in norm.items()}


def paired_ensembles(curves, stimulus):
    weights = {"Serum": (1., 2., 1.), "EGF": (1., 1., 2.),
               "FGF": (1., 1.5, 1.5), "PDGF": (1., 1.5, 1.5)}[stimulus]
    return {family: sum(w * curves[donor + suffix] for w, donor in zip(weights, ("Fan", "Chang", "Waters"))) / 4.
            for family, suffix in (("empirical", ""), ("kinetic", "_fit"))}


def gu_calibration(genes, curves, study):
    """Equal weight per experimental arm, including when available gene panels differ."""
    audit = {}
    for arm, (times, records) in study.items():
        idx = [i for i, g in enumerate(genes) if g in records and np.isfinite(records[g]).all()]
        true = np.stack([records[genes[i]] for i in idx])
        raw = paired_ensembles(curves, arm.split("_")[1])
        pred = {k: interpolate(GRID, v[idx], times) for k, v in raw.items()}
        audit[arm] = {"n": len(idx), "constant": float(np.mean(abs(true))),
                      **{k: [float(np.mean(abs(true - a*v))) for a in AMPLITUDES] for k, v in pred.items()}}
    selected = {k: AMPLITUDES[np.argmin(np.mean([row[k] for row in audit.values()], axis=0))]
                for k in ("empirical", "kinetic")}
    return audit, selected


def gu_curve(gu, arm, genes):
    times, profiles = gu[arm]
    if not np.all(np.diff(times) > 0) or min(HOURS) < times[0] or max(HOURS) > times[-1]:
        raise ValueError("Gu donor time coverage has changed")
    return np.stack([np.interp(HOURS, times, profiles[g]) for g in genes])


def freeze(raw, weights):
    """Load only the quiescent and asynchronous samples from the receiving study."""
    model = read_json(weights)
    source, curves = train(raw, model)
    gu = receiver(raw, "Gu")
    audit, selected = gu_calibration(source, curves, gu)
    controls = read_counts(raw, ("Q", "A"))
    arms = ("WI-38_Serum", "2091_Serum", "WI-38_EGF", "WI-38_FGF", "WI-38_PDGF")
    complete = {g for g in source if all(g in gu[a][1] and np.isfinite(gu[a][1][g]).all() for a in arms)}
    indices = [i for i, g in enumerate(source) if g in complete and g in controls["Q"]]
    genes = [source[i] for i in indices]
    if len(genes) < 100:
        raise ValueError("Insufficient overlap between the five independent Gu donor arms and receivers")
    paired = paired_ensembles(curves, "Serum")
    direct = {s: gu_curve(gu, s, genes) for s in arms}
    predictions = {d: interpolate(GRID, curves[d][indices], HOURS) for d in ("Fan", "Waters", "Chang")}
    predictions.update(gu_wi38_serum=direct[arms[0]], gu_dermal_serum=direct[arms[1]],
                       gu_both_serum=.5*(direct[arms[0]] + direct[arms[1]]),
                       gu_wi38_serum_half=.5*direct[arms[0]], gu_wi38_nonserum=np.mean([direct[a] for a in arms[2:]], axis=0))
    predictions["constant"] = np.zeros_like(predictions["Fan"])
    for family, values in paired.items():
        curves_at_hours = interpolate(GRID, values[indices], HOURS)
        for scale in AMPLITUDES:
            predictions[f"{family}_{scale:g}"] = scale * curves_at_hours
        predictions[family + "_gu_selected"] = selected[family] * curves_at_hours
    conditional = set()
    activated = np.array([controls["A"][g].mean() for g in genes])
    for name, values in async_methods(activated, model, HOURS).items():
        key = "async_" + name
        conditional.add(key)
        predictions[key] = values
    t, giotti = receiver(raw, "Giotti", 6.)["Giotti"]
    if list(t) != [-1., 0., 6.]:
        raise ValueError("Giotti six-hour training design changed")
    # Fit the reference correction in the donor cohort, irrespective of which
    # genes happen to pass expression filters in the receiving RNA-seq study.
    gtrain = sorted(g for g in complete if g in giotti and np.isfinite(giotti[g]).all())
    y = np.stack([giotti[g] for g in gtrain])
    x = np.stack([y[:, 0] - y[:, 1], gu_curve(gu, arms[0], gtrain)[:, 1]], axis=1)
    coefficients = {}
    for label, cols in (("two", [0, 1]), ("async_only", [0]), ("gu_only", [1])):
        pars = np.zeros(2)
        fit = lsq_linear(x[:, cols], y[:, 2] - y[:, 1], bounds=(0., 2.))
        if not fit.success:
            raise ValueError(f"Giotti calibration failed for {label}")
        pars[cols] = fit.x
        coefficients[label] = pars.tolist()
        for gate in ("flat", "linear") if 0 in cols else ("flat",):
            key = "giotti_" + label + "_" + gate
            if 0 in cols:
                conditional.add(key)
            clock = HOURS / 6. if gate == "linear" else np.ones(len(HOURS))
            predictions[key] = pars[0]*activated[:, None]*clock + pars[1]*direct[arms[0]]
    return {"genes": genes, "hours": HOURS.tolist(), "conditional": sorted(conditional),
            "amplitudes": AMPLITUDES, "gu_audit": audit, "selected": selected,
            "giotti_calibration_genes": len(gtrain), "coefficients": coefficients,
            "forecasts": {k: v.round(6).tolist() for k, v in predictions.items()},
            "inputs": {p.name: digest(p) for p in [weights, *(raw / name for name in ARCHIVE)]}}


def score(raw, lock, expected):
    if digest(lock) != expected:
        raise ValueError("Receiving forecast has changed")
    frozen = read_json(lock)
    for filename in ("wi38-counts.tar", "hgnc.tsv"):
        if digest(raw / filename) != frozen["inputs"][filename]:
            raise ValueError("Receiving assay or mapping has changed")
    genes = frozen["genes"]
    labels = read_counts(raw, ("Q", "3hR", "6hR"))
    truth = np.stack([np.stack([labels[s][g] for g in genes]) for s in ("3hR", "6hR")], axis=1)
    pred = {k: np.array(v) for k, v in frozen["forecasts"].items()}
    groups = {"all": set(genes), "cycle": set(SENTINELS)}
    return {"forecast_sha256": expected, "n": len(genes),
            "pooled": summarize(pred, truth.mean(axis=2), genes, groups, HOURS),
            "per_replicate": {str(i+1): summarize(pred, truth[:, :, i], genes, groups, HOURS) for i in range(2)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "score"))
    for argument in ("raw", "model", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--expected")
    args = parser.parse_args()
    payload = freeze(args.raw, args.model) if args.mode == "freeze" else score(args.raw, args.model, args.expected)
    write_json(args.output, payload)
    print(digest(args.output))
