"""Pair frozen pluripotent-cell kernels with the published Liu forecasts by intervention and gene."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_crispri_genome import target_metrics
from competitive_pluripotent import identification, row_correlations


def named_indices(source, desired):
    positions = {name: i for i, name in enumerate(source)}
    if len(positions) != len(source) or len(set(desired)) != len(desired):
        raise ValueError("Duplicate identities on comparison axis")
    missing = set(desired) - positions.keys()
    if missing:
        raise ValueError(f"Missing identities on comparison axis: {sorted(missing)[:5]}")
    return np.asarray([positions[name] for name in desired], dtype=int)


def score_rows(targets, genes, available, truth, profiles, min_genes=100):
    if truth.shape != (len(targets), len(genes)) or any(p.shape != truth.shape for p in profiles.values()):
        raise ValueError("Incompatible truth or prediction axes")
    if any(not np.isfinite(p).all() for p in profiles.values()):
        raise ValueError("Nonfinite predictions require an explicit common scoring rule")
    rows = []
    for i, target in enumerate(targets):
        mask = available & np.isfinite(truth[i]) & (genes != target)
        if mask.sum() < min_genes:
            continue
        methods = {}
        for method, pred in profiles.items():
            values = pred[i].astype(float)
            mae, corr = target_metrics(truth[i], values, mask)
            constant = bool(np.ptp(values[mask]) == 0.)
            methods[method] = dict(mae=mae, correlation=0. if constant else corr, constant=constant)
        rows.append(dict(target=target, n=int(mask.sum()), methods=methods))
    return rows


def summarize(rows, pairs):
    if not rows:
        raise ValueError("No eligible interventions")
    # All methods use identical intervention indices in each bootstrap draw.
    draws = np.random.default_rng(11693).integers(len(rows), size=(10000, len(rows)))
    metrics = ("mae", "correlation")
    scores, summary = {}, {}
    for method in rows[0]["methods"]:
        scores[method] = {metric: np.array([r["methods"][method][metric] for r in rows]) for metric in metrics}
        summary[method] = {key: float(v.mean()) for key, v in scores[method].items()}
        summary[method]["constant"] = sum(r["methods"][method]["constant"] for r in rows)
    paired = {}
    for a, b in pairs:
        shifts = {}
        for metric in metrics:
            difference = scores[a][metric] - scores[b][metric]
            samples = difference[draws].mean(axis=1)
            wins = difference > 0 if metric == "correlation" else difference < 0
            shifts[metric] = dict(mean=float(difference.mean()), wins=int(wins.sum()), ties=int((difference == 0).sum()),
                                  ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
                                  ci99375=np.percentile(samples, [.3125, 99.6875]).tolist())
        paired[a + "_minus_" + b] = shifts
    return dict(n=len(rows), targets=[r["target"] for r in rows],
                gene_range=[min(r["n"] for r in rows), max(r["n"] for r in rows)], means=summary, paired=paired)


def specificity(truth, profiles, available):
    # Centering belongs to retrospective scoring only. Subtract a reference row before the
    # mean so identical profiles remain exactly zero in floating-point arithmetic.
    mask = available & np.isfinite(truth).all(axis=0)
    def centered(matrix):
        difference = matrix[:, mask].astype(float) - matrix[0, mask]
        return difference - difference.mean(axis=0)
    actual = centered(truth)
    stats = {}
    for name, profile in profiles.items():
        pred = centered(profile)
        stats[name] = dict(centered_correlation=float(row_correlations(actual, pred).mean()),
                           centered_identification=identification(actual, pred))
    return stats


def checked_hash(path, expected):
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return actual


def compare(site, root, truth_dir, kernel_dir, source, origin, frozen, split):
    info = frozen[site]
    genes = np.asarray(origin["genes"])
    targets = info["test_ids"]
    if targets != split["splits"]["test"] or len(targets) != 60:
        raise ValueError("Kernel target order differs from preassigned intervention split")
    path = kernel_dir / ("conditioned_" + site + ".npz")
    checks = dict(kernel=checked_hash(path, info["bank_sha256"]))
    truth_file = truth_dir / (site + ".npz")
    truth_seal = load(root / ("competitive_pluripotent_" + site + "_test.json.gz"))
    checks["truth"] = checked_hash(truth_file, truth_seal["held_sha256"])
    with np.load(truth_file, allow_pickle=False) as obs:
        if obs["split"].item() != "test" or obs["axes_sha256"].item() != split["axes_sha256"]:
            raise ValueError("Unexpected source split or axes")
        truth_rows = named_indices(obs["targets"].tolist(), targets)
        truth_columns = named_indices(obs["genes"].tolist(), genes)
        all_values = obs["effect"]
        if np.isfinite(all_values[~np.isin(obs["targets"], targets)]).any():
            raise ValueError("Received non-test outcomes")
        truth = all_values[np.ix_(truth_rows, truth_columns)].astype(float)
    with np.load(path, allow_pickle=False) as kernel:
        selected = dict(kernel_four=info["four_source_chosen"], kernel_five=info["chosen"],
                        direct_H1="direct_H1", direct_cancer="direct_cancer", training_mean="prior_mean", zero="zero")
        profiles = {name: kernel[key] for name, key in selected.items()}
    rows = named_indices(source["targets"].tolist(), targets)
    columns = named_indices(source["genes"].tolist(), genes)
    for method in ("training", "other_four", "other_five", "weighted_four", "weighted_five"):
        profiles["liu_" + method] = source[site + "_" + method][np.ix_(rows, columns)]
    available = np.zeros(len(genes), dtype=bool)
    available[info["gene_indices"]] = True
    pairs = [("kernel_" + tier, "liu_" + model + "_" + tier)
             for tier in ("four", "five") for model in ("other", "weighted")]
    pairs += [("kernel_four", m) for m in ("direct_cancer", "liu_training", "training_mean", "zero")]
    pairs += [("kernel_five", m) for m in ("direct_H1", "liu_training", "training_mean", "zero")]
    pairs += [("direct_H1", m) for m in ("liu_other_five", "liu_weighted_five", "direct_cancer")]
    primary = score_rows(targets, genes, available, truth, profiles)
    strict = score_rows(targets, genes, available & ~np.isin(genes, origin["targets"]), truth, profiles)
    supported = [r for r in primary if not any(r["methods"][m]["constant"]
                 for m in ("liu_training", "liu_other_four", "liu_other_five"))]
    kept = named_indices(targets, [r["target"] for r in primary])
    identity = specificity(truth[kept], {k: p[kept] for k, p in profiles.items()},
                           available & ~np.isin(genes, origin["targets"]))
    return dict(centered_specificity=identity, input_hashes=checks, kernel_four=info["four_source_chosen"], kernel_five=info["chosen"],
                development=info["training"], validation=info["validation"], reserved=len(targets),
                primary=summarize(primary, pairs), bilinear_supported=summarize(supported, pairs),
                all_intervention_outputs_removed=summarize(strict, pairs), per_intervention=primary,
                unavailable=sorted(set(targets) - {r["target"] for r in primary}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results_dir", "kernel_dir", "liu_bank", "truth_dir", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root = args.results_dir
    origin_file = root / "competitive_crispri_genome_frozen.json.gz"
    frozen_file = root / "competitive_crispri_pluripotent_frozen.json.gz"
    split_file = root / "competitive_pluripotent_split.json"
    if sha256(origin_file.read_bytes()).hexdigest() != load(split_file)["axes_sha256"]:
        raise ValueError("Kernel output axes inconsistent with truth registration")
    origin, frozen, split = load(origin_file), load(frozen_file), load(split_file)
    source_seal = root / "competitive_arc_reference_ipsc_frozen.json.gz"
    checks = dict(liu_bank=checked_hash(args.liu_bank, load(source_seal)["sha256"]))
    for p in (origin_file, frozen_file, source_seal, split_file):
        checks[p.name] = sha256(p.read_bytes()).hexdigest()
    with np.load(args.liu_bank, allow_pickle=False) as source:
        sites = {s: compare(s, root, args.truth_dir, args.kernel_dir, source, origin, frozen, split)
                 for s in ("nour", "feng_genome")}
    dump(args.out, dict(sites=sites, checksums=checks, bootstrap_seed=11693, bootstrap_draws=10000))
    for site, report in sites.items():
        print(site, report["primary"]["n"], report["primary"]["means"])
