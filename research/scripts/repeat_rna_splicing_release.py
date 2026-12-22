"""Seal complete two-laboratory forecasts and compare them with original four-hour RNA."""

import argparse
import gzip
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import spearmanr
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest
from repeat_rna_splicing_issue import SITES
from repeat_rna_splicing_model import CAPS, WIDTHS, NOMINEE, fractions
from repeat_rna_splicing_source import gene_id, project, verify_originals

ENGINES = (
    "native",
    "published",
    "conventional",
    "boosted",
    "tabicl",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
)
ALPHA = 0.05 / (53 * 54)
ANNOTATION = "e77a9568d8783f432a03f5e49d8f52d89e8b0e795382cfcb1d93bbd279b0c2b9"


def expected_names(kind):
    if kind == "native":
        return {
            f"physics/{p}_cap{c}_prior{w}"
            for p in ("two_pool", "single_pool")
            for c in CAPS
            for w in WIDTHS
        } | {
            "native/calibrated_two_pool",
            "native/calibrated_single_pool",
            "native/without_precursor_flow",
            "physics/maximum_likelihood_single_pool",
            "physics/maximum_likelihood_two_pool",
        }
    if kind == "published":
        return {
            "published/dynamo_" + p
            for p in ("single_step", "two_step_balanced", "two_step_measured_pool")
        }
    if kind in ("conventional", "boosted"):
        learners = (
            (
                "linear",
                "ridge",
                "nearest",
                "extra_trees",
                "forest",
                "hist_absolute_error",
                "hist_squared_error",
            )
            if kind == "conventional"
            else ("catboost", "lightgbm", "xgboost")
        )
        names = {p + "/" + m for p in ("direct", "one_pool_residual") for m in learners}
        if kind == "conventional":
            names.update(
                "simple/" + p
                for p in (
                    "time_zero",
                    "persistence",
                    "raw_persistence",
                    "linear_continuation",
                    "exponential",
                    "median",
                    "shared_decay",
                    "shrink_half",
                )
            )
        return names
    if kind not in ENGINES:
        raise ValueError("Unknown competitor")
    summaries = ("median", "quantile_average" if kind.startswith("kumo_") else "mean")
    return {
        f"public/{kind}/{mode}/{k}"
        for mode in ("direct", "residual")
        for k in summaries
    }


def seal(root):
    reg = json.loads((root / "packet_registry.json").read_text())
    path = root / "inputs/physical_packet.npz"
    if digest(path) != reg["packets"]["physical_packet"]:
        raise ValueError("Different receiving roster")
    with np.load(path) as z:
        ids = z["query_ids"]
    receipts = {}
    for engine in ENGINES:
        f = root / "parts" / (engine + ".npz")
        cert = f.with_suffix(".json")
        meta = json.loads(cert.read_text())
        if (
            digest(f) != meta["bank"]
            or meta["plan"] != reg["plan"]
            or meta["input"] != reg["packets"]["physical_packet"]
        ):
            raise ValueError("Different scientific receipt")
        with np.load(f) as z:
            p = z["values"]
            names = z["names"]
            if (
                not np.array_equal(z["ids"], ids)
                or sorted(names) != sorted(expected_names(engine))
                or p.shape != (len(ids), len(names))
                or not ((p >= 0) & (p <= 1)).all()
            ):
                raise ValueError("Incomplete fixed RNA predictions")
        receipts[engine] = {
            "numerical": meta["bank"],
            "receipt": digest(cert),
            "names": sorted(names),
        }
    immutable(
        root / "forecast_seal.json",
        {
            "plan": reg["plan"],
            "input": digest(path),
            "calibration_packet": digest(root / "packet_registry.json"),
            "banks": receipts,
            "queries": len(ids),
            "methods": sum(len(r["names"]) for r in receipts.values()),
        },
    )


def counts_fraction(pos, neg):
    denom = pos + neg
    return np.divide(pos, denom, out=np.full(np.shape(pos), np.nan), where=denom > 0)


def strata(counts):
    return (counts[:, 2] + counts[:, 3] >= 10) & (counts[:, 6] + counts[:, 7] >= 10)


def compare(truth, values, names, group, draws, seed, nominee=NOMINEE, alpha=ALPHA):
    index = list(names).index(nominee)
    loss = np.abs(values - truth[:, None])
    gaps = loss - loss[:, [index]]
    alias = np.all(values == values[:, [index]], axis=0)
    other = np.arange(len(names)) != index
    distinct = ~alias
    if not distinct.any():
        raise ValueError("No distinct competitor")
    _, block = np.unique(group, return_inverse=True)
    bsize = np.bincount(block)
    accumulated = np.zeros((len(bsize), len(names)))
    np.add.at(accumulated, block, gaps)
    rng = np.random.default_rng(seed)
    boots = np.empty((draws, len(names)))
    probs = np.full(len(bsize), 1 / len(bsize))
    for lo in range(0, draws, 48):
        hi = min(lo + 48, draws)
        w = rng.multinomial(len(bsize), probs, size=hi - lo).astype(float)
        boots[lo:hi] = (w @ accumulated) / (w @ bsize)[:, None]
    point = loss.mean(axis=0)

    def interval(v):
        return {
            "ordinary": np.quantile(v, [0.025, 0.975]).tolist(),
            "family_lower": float(np.quantile(v, alpha, method="lower")),
        }

    return {
        "genes": len(truth),
        "blocks": len(bsize),
        "draws": draws,
        "family_alpha": alpha,
        "expected_draws_in_family_tail": draws * alpha,
        "all_equal_predictions": [n for n, a, b in zip(names, alias, other) if a and b],
        "strongest_distinct": names[
            np.flatnonzero(distinct)[np.argmin(point[distinct])]
        ],
        "all_competitors": interval(boots[:, other].min(axis=1)),
        "distinct_competitors": interval(boots[:, distinct].min(axis=1)),
        "methods": {
            n: {
                "mae": float(point[k]),
                "mae_minus_nominee": float(point[k] - point[index]),
                **interval(boots[:, k]),
            }
            for k, n in enumerate(names)
        },
    }


def chromosomes(annotation):
    if digest(annotation) != ANNOTATION:
        raise ValueError("Different GENCODE v29 annotation")
    chromosomes = {}
    with gzip.open(annotation, "rt") as source:
        for line in source:
            if line.startswith("#"):
                continue
            columns = line.split("\t")
            if columns[2] != "gene":
                continue
            match = re.search(r'\bgene_id "([^"]+)"', columns[8])
            stable = gene_id(match[1]) if match else None
            if stable:
                if stable in chromosomes and chromosomes[stable] != columns[0]:
                    chromosomes[stable] = "ambiguous"
                else:
                    chromosomes[stable] = columns[0]
    return chromosomes


def complete_measurements(root, source, companion):
    from repeat_rna_count_uncertainty_release import seal_pair

    seal_pair(companion, root)
    reg = json.loads((root / "input_registry.json").read_text())
    if verify_originals(source) != reg["sources"]:
        raise ValueError("Different physical RNA acquisition")
    with np.load(root / "inputs/physical_packet.npz") as packet:
        for site in SITES:
            genes = packet["query_genes"][packet["query_sites"] == site]
            matrix = project(source, site, 4, set(genes), ("sl", "su")).reindex(
                genes, fill_value=0
            )
            if set(matrix.index) != set(genes):
                raise ValueError("Missing or duplicated receiving gene")
            path = root / "held" / (site + ".npz")
            path.parent.mkdir(exist_ok=True)
            groups = matrix["sl"].columns.to_numpy(str)
            payload = {
                "genes": genes,
                "groups": groups,
                "sl": matrix["sl"].to_numpy(),
                "su": matrix["su"].loc[:, groups].to_numpy(),
                "seal": np.array(digest(root / "forecast_seal.json")),
                "joint_seal": np.array(digest(companion / "joint_forecast_seal.json")),
            }
            if path.exists():
                with np.load(path) as old:
                    if any(not np.array_equal(old[k], v) for k, v in payload.items()):
                        raise ValueError("Held observations changed")
            else:
                with path.open("xb") as f:
                    np.savez_compressed(f, **payload)


def correlation(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def score(root, annotation):
    seal(root)
    paths = [root / "parts" / (engine + ".npz") for engine in ENGINES]
    score_banks(
        root, annotation, paths, root, root / "forecast_seal.json", NOMINEE, ALPHA
    )


def score_banks(root, annotation, paths, destination, seal_path, nominee, alpha):
    names, columns = [], []
    for path in paths:
        with np.load(path) as z:
            names.extend(z["names"].tolist())
            columns.append(z["values"])
    values = np.column_stack(columns)
    if len(set(names)) != len(names):
        raise ValueError("A forecast name occurs twice")
    with np.load(root / "inputs/physical_packet.npz") as packet:
        sites = packet["query_sites"]
        genes = packet["query_genes"]
        counts = packet["query_counts"]
    chrmap = chromosomes(annotation)
    physical = {}
    for site in SITES:
        with np.load(root / "held" / (site + ".npz")) as z:
            if str(z["seal"]) != digest(
                root / "forecast_seal.json"
            ) or not np.array_equal(genes[sites == site], z["genes"]):
                raise ValueError("Different released observations")
            physical[site] = dict(z)
    observed = {
        s: set(d["genes"][(d["sl"] + d["su"]).sum(axis=1) > 0])
        for s, d in physical.items()
    }
    common = set.intersection(*observed.values())
    report = {
        "seal": digest(seal_path),
        "nominee": nominee,
        "forecast_count": len(names),
        "chromosome_annotation": ANNOTATION,
        "sites": {},
    }
    for i, site in enumerate(SITES):
        keep = sites == site
        d = physical[site]
        n = (d["sl"] + d["su"]).sum(axis=1)
        y = counts_fraction(d["sl"].sum(axis=1), d["su"].sum(axis=1))
        obs = n > 0
        predictions = values[keep]
        early = fractions(counts[keep, 4:])[1]
        pc = strata(counts[keep])
        gene = d["genes"]
        chrom = np.array([chrmap.get(g, "unmapped") for g in gene])
        q = {
            "eligible": len(y),
            "observed": int(obs.sum()),
            "missing": int((~obs).sum()),
            "chromosome_unassigned": int(
                (obs & np.isin(chrom, ["unmapped", "ambiguous"])).sum()
            ),
            "panels": {},
        }
        for key, mask in {
            "primary": obs,
            "at_least_20": n >= 20,
            "common": np.isin(gene, list(common)) & obs,
            "high_precursor": pc & obs,
            "low_precursor": ~pc & obs,
        }.items():
            q["panels"][key] = {
                "n": int(mask.sum()),
                "methods": {
                    name: {
                        "mae": float(np.mean(abs(predictions[mask, k] - y[mask]))),
                        "change_spearman": correlation(
                            predictions[mask, k] - early[mask], y[mask] - early[mask]
                        ),
                    }
                    for k, name in enumerate(names)
                },
            }
        for kind, g in (("gene", gene), ("chromosome", chrom)):
            q[kind + "_intervals"] = compare(
                y[obs],
                predictions[obs],
                names,
                g[obs],
                131072,
                5300 + 10 * i + (kind == "gene"),
                nominee,
                alpha,
            )
        # Between independent cells or plates, even and odd group indices define
        # two disjoint pools. Actual plate resampling keeps the issued forecasts fixed.
        halves = [
            counts_fraction(d["sl"][:, j::2].sum(axis=1), d["su"][:, j::2].sum(axis=1))
            for j in (0, 1)
        ]
        shared = np.isfinite(halves[0]) & np.isfinite(halves[1])
        q["observed_reproducibility"] = {
            "physical_groups": d["groups"].tolist(),
            "matched": int(shared.sum()),
            "split_mae": float(np.mean(abs(halves[0][shared] - halves[1][shared]))),
            "split_spearman": correlation(halves[0][shared], halves[1][shared]),
        }
        if site == "Utrecht":
            q["plate_intervals"] = plate_comparison(d, predictions, names, nominee)
        report["sites"][site] = q
    immutable(destination / "held_results.json", report)


def plate_comparison(d, predictions, names, nominee=NOMINEE):
    n = len(d["groups"])
    rng = np.random.default_rng(5353)
    method = list(names).index(nominee)
    draws = 4096
    out = np.empty((draws, len(names)))
    sizes = []
    for i, w in enumerate(rng.multinomial(n, np.full(n, 1 / n), size=draws)):
        y = counts_fraction(d["sl"] @ w, d["su"] @ w)
        valid = np.isfinite(y)
        sizes.append(int(valid.sum()))
        out[i] = np.abs(predictions[valid] - y[valid, None]).mean(axis=0)
    gap = out - out[:, [method]]
    other = np.arange(len(names)) != method
    distinct = ~np.all(predictions == predictions[:, [method]], axis=0)
    return {
        "draws": draws,
        "plates": n,
        "scored_gene_range": [min(sizes), max(sizes)],
        "ordinary_all": np.quantile(gap[:, other].min(axis=1), [0.025, 0.975]).tolist(),
        "ordinary_distinct": np.quantile(
            gap[:, distinct].min(axis=1), [0.025, 0.975]
        ).tolist(),
        "methods": {
            k: np.quantile(gap[:, j], [0.025, 0.975]).tolist()
            for j, k in enumerate(names)
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "open", "score"))
    cli.add_argument("root", type=Path)
    cli.add_argument("source_or_annotation", nargs="?", type=Path)
    cli.add_argument("--companion", type=Path)
    args = cli.parse_args()
    if args.stage == "seal":
        seal(args.root)
    elif args.stage == "open":
        if args.companion is None:
            cli.error("Opening counts requires the joint family-56 forecast seal")
        complete_measurements(args.root, args.source_or_annotation, args.companion)
    else:
        score(args.root, args.source_or_annotation)
