"""Compare predicted biomass dependency to a 35-day measured MCF10A gene-depletion screen."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, median


def binary_metrics(labels, scores, calls):
    if not len(labels) == len(scores) == len(calls) or not labels:
        raise ValueError("Need a nonempty matched class, score and call for every gene")
    counts = Counter(zip(labels, calls))
    tp, fn, tn, fp = (
        counts[True, True],
        counts[True, False],
        counts[False, False],
        counts[False, True],
    )
    if not (tp + fn and tn + fp):
        raise ValueError("Both observed classes must be present")
    divisor = math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp))
    # Exact-score ties enter the precision-recall curve together.
    groups = defaultdict(lambda: [0, 0])
    for s, y in zip(scores, labels):
        groups[s][0] += int(y)
        groups[s][1] += 1
    hits = total = 0
    ap = 0.0
    for s in sorted(groups, reverse=True):
        gained, n = groups[s]
        hits += gained
        total += n
        ap += hits / total * gained / (tp + fn)
    return dict(
        n=len(labels),
        positives=tp + fn,
        prevalence=(tp + fn) / len(labels),
        TP=tp,
        FN=fn,
        TN=tn,
        FP=fp,
        balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2,
        MCC=(tp * tn - fp * fn) / divisor if divisor else 0.0,
        average_precision=ap,
    )


def guide_dropout(before, after, before_total, after_total):
    return math.log2(((after + 0.5) / after_total) / ((before + 0.5) / before_total))


def donor_fit(training, labels, target):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    training = np.asarray(training, dtype=float)
    labels = np.asarray(labels, dtype=float)
    center, scale = training.mean(axis=0), training.std(axis=0)
    scale[scale == 0] = 1.0
    z = np.column_stack([np.ones(len(labels)), (training - center) / scale])
    prevalence = labels.mean()
    if not 0 < prevalence < 1:
        raise ValueError("Donor calibration requires both classes")
    weights = np.where(labels, 0.5 / prevalence, 0.5 / (1 - prevalence))

    def objective(beta):
        logits = z @ beta
        cost = (
            np.sum(weights * (np.logaddexp(0, logits) - labels * logits))
            + np.dot(beta[1:], beta[1:]) / 2
        )
        gradient = z.T @ (weights * (expit(logits) - labels))
        gradient[1:] += beta[1:]
        return cost, gradient

    fit = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Donor fit failed: {fit.message}")
    scores = expit(fit.x[0] + ((np.asarray(target) - center) / scale) @ fit.x[1:])
    return scores, dict(
        n=len(labels),
        training_prevalence=float(prevalence),
        coefficients=fit.x.tolist(),
        center=center.tolist(),
        scale=scale.tolist(),
    )


def count_screen(path, cell):
    with gzip.open(path, "rt") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    start = cell + "_Day0"
    end = cell + ("_DMSO_Day35" if cell == "CAL-120" else "_Day35")
    columns = {"sgRNA", "Gene", start, end}
    if cell == "CAL-120":
        columns.add("CAL-120_Iinfi_Day35")
    if set(rows[0]) != columns:
        raise ValueError(f"Unrecognized sample columns for {cell}")
    before_total = sum(int(row[start]) for row in rows)
    after_total = sum(int(row[end]) for row in rows)
    grouped = defaultdict(list)
    excluded = Counter()
    seen = set()
    for row in rows:
        key = row["sgRNA"]
        if key in seen:
            raise ValueError(f"Repeated guide ID in {cell}")
        seen.add(key)
        symbol = row["Gene"].strip()
        # Several released gene labels were converted to Excel dates, sometimes merging two genes.
        if (
            symbol == "AAVS1"
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", symbol)
            or re.fullmatch(r"\d+-(?:Mar|Sep|Oct|Dec)", symbol, re.I)
        ):
            excluded[symbol] += 1
            continue
        if int(row[start]) >= 30:
            grouped[symbol].append(
                guide_dropout(int(row[start]), int(row[end]), before_total, after_total)
            )
    return (
        {g: median(x) for g, x in grouped.items() if len(x) >= 3},
        dict(
            total_rows=len(rows),
            starting_reads=before_total,
            ending_reads=after_total,
            excluded_non_gene_or_ambiguous_labels=dict(excluded),
        ),
    )


def evaluate(source):
    from scipy.stats import spearmanr

    models = {
        k: json.loads((source / (k + ".json")).read_text())
        for k in ("human2", "context")
    }
    calls, metadata = {}, {}
    for cell in ("MCF10A", "MCF7", "MDA-MB-231", "CAL-120"):
        calls[cell], metadata[cell] = count_screen(source / (cell + ".tsv.gz"), cell)
        metadata[cell]["eligible_genes"] = len(calls[cell])
    names = {
        g: row["name"] for g, row in models["human2"]["genes"].items() if row["name"]
    }
    mapped = {}
    mapping = {}
    for model, obj in models.items():
        aligned = defaultdict(list)
        for gene_id, row in obj["genes"].items():
            symbol = names.get(gene_id)
            if symbol:
                aligned[symbol].append(row)
        mapped[model] = {
            symbol: rows[0]
            for symbol, rows in aligned.items()
            if len(rows) == 1 and rows[0]["loss"] is not None
        }
        mapping[model] = dict(
            model_genes=len(obj["genes"]),
            identities_within_human2=len(aligned),
            unambiguous_scored_symbols=len(mapped[model]),
            solver_statuses=dict(
                Counter(row["status"] for row in obj["genes"].values())
            ),
            WT_optimum=obj["wild_type_growth"],
            witness_checks=obj["witness_checks"],
        )
    target = calls["MCF10A"]
    thresholds = {
        "twofold": -1.0,
        "threefold": -math.log2(3.0),
        "bottom_decile": sorted(target.values())[int(0.1 * len(target)) - 1],
    }
    cellular = {
        g: -mean([calls["MCF7"][g], calls["CAL-120"][g]])
        for g in calls["MCF7"].keys() & calls["CAL-120"].keys()
    }
    panels = {
        "all_eligible": set(target),
        "both_models_and_reference": set.intersection(
            set(target), set(mapped["human2"]), set(mapped["context"]), set(cellular)
        ),
    }
    for m, rows in mapped.items():
        panels[m + "_covered"] = set(rows) & set(target)
        panels[m + "_outside"] = set(target) - set(rows)
        if any(r["status"] == "infeasible" for r in rows.values()):
            panels[m + "_optimal_only"] = {
                g for g, r in rows.items() if g in target and r["status"] == "optimal"
            }
    metrics = {}
    for name, panel in panels.items():
        genes = sorted(panel)
        obs = [target[g] for g in genes]
        info = {"genes": len(genes), "metrics": {}}
        for threshold, cut in thresholds.items():
            labels = [v <= cut for v in obs]
            entries = {
                "no_dependency": binary_metrics(
                    labels, [0.0] * len(genes), [False] * len(genes)
                )
            }
            for m, rows in mapped.items():
                if not panel.issubset(rows):
                    continue
                ranking = [rows[g]["loss"] for g in genes]
                entries[m] = binary_metrics(labels, ranking, [v > 0.9 for v in ranking])
                degree = [rows[g]["blocked_reactions"] for g in genes]
                entries[m + "_disabled_reaction_count"] = binary_metrics(
                    labels, degree, [v > 0 for v in degree]
                )
                if threshold == "twofold":
                    entries[m]["spearman_with_measured_depletion"] = float(
                        spearmanr(ranking, [-v for v in obs]).statistic
                    )
            if panel.issubset(cellular):
                scores = [cellular[g] for g in genes]
                entries["two_cell_transfer"] = binary_metrics(
                    labels, scores, [v >= -cut for v in scores]
                )
                for cell in ("MCF7", "CAL-120"):
                    values = [-calls[cell][g] for g in genes]
                    entries[cell + "_transfer"] = binary_metrics(
                        labels, values, [v >= -cut for v in values]
                    )
            info["metrics"][threshold] = entries
        metrics[name] = info
    # Fit with the other breast cell line as an independent donor label.
    # MCF10A never supplies features, thresholds or outcomes for calibration.
    target_genes = sorted(panels["both_models_and_reference"])
    train_genes = sorted(set(mapped["human2"]) & set(mapped["context"]) & set(cellular))
    calibrated = {}
    labels = [target[g] <= -1 for g in target_genes]
    for name, include_fba in (("donor_only", False), ("donor_plus_flux_balance", True)):
        scores = []
        provenance = {}
        for source_cell, fitted_cell in (("MCF7", "CAL-120"), ("CAL-120", "MCF7")):

            def features(g):
                observed = [-calls[source_cell][g]]
                if include_fba:
                    observed.extend(mapped[m][g]["loss"] for m in ("human2", "context"))
                return observed

            fold, fit = donor_fit(
                [features(g) for g in train_genes],
                [calls[fitted_cell][g] <= -1 for g in train_genes],
                [features(g) for g in target_genes],
            )
            scores.append(fold)
            provenance[fitted_cell] = fit
        combined = (scores[0] + scores[1]) / 2
        calibrated[name] = dict(
            metrics=binary_metrics(
                labels, combined.tolist(), (combined >= 0.5).tolist()
            ),
            fits=provenance,
            scores=dict(zip(target_genes, combined.tolist())),
        )
    # The exact screen donor/observation values let readers verify eligibility and class sensitivity.
    table = {
        g: dict(
            observed_log2_drop=target[g],
            human2=mapped["human2"].get(g),
            context=mapped["context"].get(g),
            MCF7=calls["MCF7"].get(g),
            CAL_120=calls["CAL-120"].get(g),
        )
        for g in sorted(target)
    }
    return dict(
        models=mapping,
        screen=metadata,
        metrics=metrics,
        donor_calibration=calibrated,
        observed_thresholds=thresholds,
        rows=table,
        input_sha256={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [
                source / n
                for n in (
                    "human2.json",
                    "context.json",
                    "MCF10A.tsv.gz",
                    "MCF7.tsv.gz",
                    "MDA-MB-231.tsv.gz",
                    "CAL-120.tsv.gz",
                )
            ]
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_dir", type=Path)
    print(
        json.dumps(evaluate(p.parse_args().source_dir), sort_keys=True, allow_nan=False)
    )
