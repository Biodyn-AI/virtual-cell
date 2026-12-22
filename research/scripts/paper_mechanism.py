"""Audit what mechanistic inputs add on historical molecular and fitness panels."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score

HGNC = "40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea"
CONTROLS = [
    "zero",
    "731.coupled",
    "1022.fixed",
    "1022.instant",
    "1022.median",
    "1022.shuffle",
    "direct_single",
    "direct",
]


def components(symbols, groups):
    """Connected components of overlapping families, using the assayed genes only."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    first, edges = {}, []
    for i, gene in enumerate(symbols):
        for label in groups.get(gene, ()):
            if label:
                edges.append((i, first.setdefault(label, i)))
    n = len(symbols)
    if not edges:
        return np.arange(n)
    graph = coo_matrix((np.ones(len(edges)), tuple(zip(*edges))), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def metrics(y, score, w):
    called = score >= 0.5
    return {
        "ap": float(average_precision_score(y, score, sample_weight=w)),
        "balanced_accuracy": float(balanced_accuracy_score(y, called, sample_weight=w)),
        "tp": int(np.sum(called & (y == 1))),
        "fp": int(np.sum(called & (y == 0))),
    }


def resample(difference, cluster, draws, seed):
    sizes = np.bincount(cluster)
    largest, n = sizes.argmax(), len(sizes)
    rng = np.random.default_rng(seed)
    sampled = np.empty(draws)
    omitted = np.empty(draws, bool)
    for i in range(draws):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        sampled[i] = difference(counts[cluster])
        omitted[i] = counts[largest] == 0
    counts = {
        "omitted": int(omitted.sum()),
        "negative_when_omitted": int(sum((sampled < 0) & omitted)),
        "negative_when_present": int(sum((sampled < 0) & ~omitted)),
    }
    return np.quantile(sampled, [0.025, 0.975]).tolist(), counts


def audit_essentiality(hgnc):
    raw = gzip.decompress(
        Path("results/mcf10a_metabolic_essentiality_multitask.json.gz").read_bytes()
    )
    original = json.loads(
        gzip.decompress(
            Path(
                "results/mcf10a_metabolic_essentiality_replication.json.gz"
            ).read_bytes()
        )
    )
    if (
        sha256(raw).hexdigest() != original["pinned_sha256"]["hybrid.json"]
        or sha256(hgnc.read_bytes()).hexdigest() != HGNC
    ):
        raise ValueError("Changed frozen input")
    models = json.loads(raw)["donor_calibration"]
    donor, hybrid = (
        models[k]["scores"] for k in ("donor_only", "donor_plus_flux_balance")
    )
    labels = original["observations"]
    genes = sorted(labels.keys() & donor.keys())
    if len(genes) != 1457 or set(genes) != labels.keys() & hybrid.keys():
        raise ValueError("Screen mismatch")
    with hgnc.open() as stream:
        groups = {
            r["symbol"]: r["gene_group_id"].split("|")
            for r in csv.DictReader(stream, delimiter="\t")
            if r["status"] == "Approved" and r["gene_group_id"]
        }
    cluster = components(genes, groups)
    size = np.bincount(cluster)
    arrays = [np.array([scores[g] for g in genes]) for scores in [donor, hybrid]]
    report = {
        "n": len(genes),
        "grouped": sum(g in groups for g in genes),
        "components": len(size),
        "singleton": int(sum(size == 1)),
        "largest": int(max(size)),
        "endpoints": {},
    }
    beta = np.array([labels[g]["beta"] for g in genes])
    fdr = np.array([labels[g]["fdr"] for g in genes])
    outcomes = {str(t): (beta < 0) & (fdr <= t) for t in [0.01, 0.05, 0.10]}
    outcomes["bottom_decile"] = beta <= original["bottom_decile_beta"]
    seed = 1137
    report.update(draws=4096, seed=seed)
    for endpoint, y in outcomes.items():
        scores = [metrics(y, a, np.ones(len(y))) for a in arrays]
        if endpoint in ("0.05", "bottom_decile"):
            table = original["metrics"]["common"][
                "FDR" if endpoint == "0.05" else endpoint
            ]
            for row, name in zip(scores, ["donor_only", "donor_plus_flux_balance"]):
                ref = table[name]
                np.testing.assert_allclose(
                    [row["ap"], row["balanced_accuracy"], row["tp"], row["fp"]],
                    [
                        ref["average_precision"],
                        ref["balanced_accuracy"],
                        ref["TP"],
                        ref["FP"],
                    ],
                    atol=1e-12,
                    rtol=0,
                )

        def difference(weight, y=y):
            before, after = [
                average_precision_score(y, a, sample_weight=weight) for a in arrays
            ]
            return float(after - before)

        omissions = [difference(cluster != j) for j in np.flatnonzero(size > 1)]
        interval, subset = resample(difference, cluster, report["draws"], seed)
        report["endpoints"][endpoint] = {
            "positives": int(y.sum()),
            "donor": scores[0],
            "hybrid": scores[1],
            "gain": scores[1]["ap"] - scores[0]["ap"],
            "equal_component_gain": difference(1 / size[cluster]),
            "omit_component": [min(omissions), max(omissions)],
            "component_interval": interval,
            "largest_component_draws": subset,
        }
    return report


def contrasts(rows):
    panels = defaultdict(dict)
    for row in rows:
        key, name = row["panel"], row["comparison"]
        if (
            row["model"] != "1022.coupled"
            or not key.endswith(("_coding", "_modeled"))
            or name not in CONTROLS
        ):
            continue
        if name in panels[key]:
            raise ValueError("Duplicate comparison")
        panels[key][name] = row
    summary = {}
    bases = {k.rsplit("_", 1)[0] for k in panels}
    if (
        len(bases) != 11
        or len(panels) != 22
        or any(set(p) != set(CONTROLS) for p in panels.values())
    ):
        raise ValueError("Partial comparison")
    for kind in ("coding", "modeled"):
        summary[kind] = {}
        for name in CONTROLS:
            source = [panels[key + "_" + kind][name] for key in sorted(bases)]

            def column(k, source=source):
                return np.array([float(r[k]) for r in source])

            gain = column("gain_pct")
            np.testing.assert_allclose(
                gain,
                100 * (1 - column("loss") / column("rival_loss")),
                rtol=0,
                atol=1e-10,
            )
            summary[kind][name] = {
                "positive": int(sum(gain > 0)),
                "median_pct": np.median(gain),
                "above": int(sum(column("lower_97_5") > 0)),
                "below": int(sum(column("upper_97_5") < 0)),
                "positive_omissions": int(sum(column("omission_min") > 0)),
                "negative_omissions": int(sum(column("omission_max") < 0)),
            }
    return {"summary": summary, "panels": dict(panels)}


if __name__ == "__main__":
    source = Path("results/systems_pause_summary.csv.gz")
    if (
        sha256(source.read_bytes()).hexdigest()
        != json.loads(Path("results/systems_pause_verification.json").read_text())[
            "summary"
        ]
    ):
        raise ValueError("Changed pause results")
    with gzip.open(source, "rt") as stream:
        pause = contrasts(csv.DictReader(stream))
    report = {"pause": pause, "essentiality": audit_essentiality(Path(sys.argv[1]))}
    Path("results/paper_mechanism.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
