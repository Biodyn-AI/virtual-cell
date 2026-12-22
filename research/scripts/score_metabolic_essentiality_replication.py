"""Score frozen metabolic fitness forecasts on an independent MCF10A genomic DNA screen."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import zipfile
from xml.etree import ElementTree as ET

from score_metabolic_essentiality_multitask import binary_metrics


def unique_observations(rows):
    counts = Counter(g for g, _, _ in rows)
    observations = {}
    for gene, beta, fdr in rows:
        if not math.isfinite(beta) or not 0 <= fdr <= 1:
            raise ValueError("Expected finite gene beta and FDR")
        if counts[gene] == 1:
            observations[gene] = dict(
                beta=beta, fdr=fdr, depleted=beta < 0 and fdr <= 0.05
            )
    return observations, sorted(g for g, n in counts.items() if n > 1)


def read_mcf10a_gdna(path):
    with zipfile.ZipFile(path) as book:
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        tabs = workbook.findall(".//{*}sheet")
        if tabs[4].get("name") != "2D" or tabs[4].get("sheetId") != "5":
            raise ValueError("Expected pinned figure 2D table")
        strings = [
            "".join(node.itertext())
            for node in ET.fromstring(book.read("xl/sharedStrings.xml"))
        ]
        source = ET.fromstring(book.read("xl/worksheets/sheet5.xml"))
    rows = []
    for row in source.findall(".//{*}row"):
        selected = {}
        for c in row.findall("{*}c"):
            col = c.get("r").rstrip("0123456789")
            if col in {"A", "E", "G"} and c.findtext("{*}v") is not None:
                value = c.findtext("{*}v")
                selected[col] = strings[int(value)] if c.get("t") == "s" else value
        if row.get("r") == "1":
            if selected != {"A": "Gene", "E": "gDNA1_beta", "G": "gDNA1_fdr"}:
                raise ValueError("Figure 2D gDNA columns changed")
        elif selected:
            rows.append((selected["A"], float(selected["E"]), float(selected["G"])))
    return unique_observations(rows)


def paired_ap_interval(labels, candidate, reference, replicates=2000):
    """Resample the same genes for both ranks, preserving observed class counts."""
    import numpy as np

    seed = 20261126
    generator = np.random.default_rng(seed)
    positives = np.flatnonzero(labels)
    negatives = np.flatnonzero(np.logical_not(labels))
    sampled_labels = [True] * len(positives) + [False] * len(negatives)
    no_calls = [False] * len(labels)
    differences = []
    for _ in range(replicates):
        indices = np.concatenate(
            [
                generator.choice(positives, len(positives), replace=True),
                generator.choice(negatives, len(negatives), replace=True),
            ]
        )
        ranks = []
        for scores in (candidate, reference):
            selected = [scores[i] for i in indices]
            ranks.append(
                binary_metrics(sampled_labels, selected, no_calls)["average_precision"]
            )
        differences.append(ranks[0] - ranks[1])
    return dict(
        interval_95=np.quantile(differences, [0.025, 0.975]).tolist(),
        replicates=replicates,
        seed=seed,
    )


def run(directory):
    from scipy.stats import spearmanr

    expected = dict(
        line.strip().split("  ")[::-1]
        for line in (directory / "replication-lock.sha256").read_text().splitlines()
    )
    required = {
        "replication_plan.md",
        "hybrid.json",
        "human2.json",
        "context.json",
        "data4.xlsx",
    }
    if set(expected) != required:
        raise ValueError("Missing or unexpected frozen input")
    for name, digest in expected.items():
        if sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed frozen input {name}")
    primary = json.loads((directory / "hybrid.json").read_text())
    human2 = json.loads((directory / "human2.json").read_text())["genes"]
    before = primary["rows"]
    hybrid = primary["donor_calibration"]
    obs, duplicates = read_mcf10a_gdna(directory / "data4.xlsx")
    scores = {
        "human2": {
            v["name"]: v["loss"]
            for v in human2.values()
            if v["name"] and v["loss"] is not None
        },
        "context": {g: r["context"]["loss"] for g, r in before.items() if r["context"]},
        "MCF7_transfer": {
            g: -r["MCF7"] for g, r in before.items() if r["MCF7"] is not None
        },
        "two_cell_transfer": {
            g: -mean([r["MCF7"], r["CAL_120"]])
            for g, r in before.items()
            if r["MCF7"] is not None and r["CAL_120"] is not None
        },
        "35_day_MCF10A": {g: -r["observed_log2_drop"] for g, r in before.items()},
    }
    scores.update({k: v["scores"] for k, v in hybrid.items()})
    cutoffs = {
        k: (0.9 if k in {"human2", "context"} else 0.5 if k in hybrid else 1.0)
        for k in scores
    }
    decile = sorted(v["beta"] for v in obs.values())[len(obs) // 10 - 1]
    panels = {
        "common": set(obs) & hybrid["donor_only"]["scores"].keys(),
        "human2": set(obs) & scores["human2"].keys(),
        "outside_human2": set(obs) - scores["human2"].keys(),
        "all": set(obs),
    }
    reports = {}
    intervals = {}
    for panel, genes in panels.items():
        gene_order = sorted(genes)
        cells = {}
        for rule in ("FDR", "bottom_decile"):
            truth = [
                obs[g]["depleted"] if rule == "FDR" else obs[g]["beta"] <= decile
                for g in gene_order
            ]
            entries = {
                "no_dependency": binary_metrics(
                    truth, [0] * len(truth), [False] * len(truth)
                )
            }
            for name, s in scores.items():
                if not genes.issubset(s):
                    continue
                values = [s[g] for g in gene_order]
                calls = [
                    (
                        v > cutoffs[name]
                        if name in {"human2", "context"}
                        else v >= cutoffs[name]
                    )
                    for v in values
                ]
                m = binary_metrics(truth, values, calls)
                m["spearman_with_depletion"] = float(
                    spearmanr(values, [-obs[g]["beta"] for g in gene_order]).statistic
                )
                entries[name] = m
            cells[rule] = entries
            if panel == "common":
                intervals[rule] = paired_ap_interval(
                    truth,
                    [scores["donor_plus_flux_balance"][g] for g in gene_order],
                    [scores["donor_only"][g] for g in gene_order],
                )
        reports[panel] = cells
    return dict(
        pinned_sha256=expected,
        observations=obs,
        duplicate_symbols=duplicates,
        bottom_decile_beta=decile,
        metrics=reports,
        exploratory_paired_AP_gain=intervals,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_dir", type=Path)
    print(json.dumps(run(p.parse_args().source_dir), sort_keys=True, allow_nan=False))
