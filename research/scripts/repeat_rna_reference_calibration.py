"""Audit the calibration folds for the four-hour RNA reference-rate forecast."""

import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np


NOMINEE = "joint/joint_known/residual/equal_blend"
INPUTS = (
    "calibration_out_of_fold.npz",
    "external_combined_forecasts.npz",
    *(f"joint_reference_fold_{k}.npz" for k in range(4)),
)


def align_rows(wanted, issued):
    positions = {key: i for i, key in enumerate(issued)}
    if (
        len(positions) != len(issued)
        or len(set(wanted)) != len(wanted)
        or set(positions) != set(wanted)
    ):
        raise ValueError("Nonunique or mismatched gene-laboratory identities")
    return np.array([positions[key] for key in wanted])


def join(banks):
    calibration, external, *joint = banks
    ids, sites, folds = (calibration[k] for k in ("ids", "sites", "folds"))
    genes = []
    for key, site, registered in zip(ids, sites, folds, strict=True):
        prefix, gene = key.split("/")
        digest = hashlib.sha256(("chase-calibration-fold/" + gene).encode()).digest()
        if prefix != site or int.from_bytes(digest[:4], "big") % 4 != registered:
            raise ValueError("Calibration gene, site, or registered fold mismatch")
        genes.append(gene)
    row = align_rows(ids, external["ids"])
    original_columns = [list(external["names"]).index(n) for n in calibration["names"]]
    if not np.array_equal(external["folds"][row], folds) or not np.array_equal(
        external["values"][row][:, original_columns], calibration["values"]
    ):
        raise ValueError("Earlier baseline forecasts or source folds changed")
    for k, bank in enumerate(joint):
        align_rows(ids[folds == k], bank["ids"])
        if not np.all(bank["folds"] == k) or not np.array_equal(
            bank["names"], joint[0]["names"]
        ):
            raise ValueError("Joint fold labels or roster disagree")
    joint_row = align_rows(ids, np.concatenate([bank["ids"] for bank in joint]))
    names = [str(n) for n in np.r_[external["names"], joint[0]["names"]]]
    values = np.column_stack(
        [
            external["values"][row],
            np.concatenate([b["values"] for b in joint])[joint_row],
        ]
    )
    actual = calibration["actual"]
    coverage = external["coverage"][row]
    if (
        len(names) != 143
        or len(set(names)) != len(names)
        or values.shape != (len(ids), len(names))
        or not np.isfinite(values).all()
        or not np.isfinite(actual).all()
        or not np.isin(coverage, (0, 1, 2)).all()
    ):
        raise ValueError("Incomplete method bank, outcomes, or rate coverage")
    return np.asarray(genes), sites, folds, coverage, names, values, actual


def exact_aliases(values, names):
    # Signed zeros represent the same prediction. Use an exact floating-point
    # comparison to confirm matches rather than grouping scaled or rounded MAEs.
    groups = {}
    for j, name in enumerate(names):
        column = values[:, j].copy()
        column[column == 0] = 0
        groups.setdefault(column.tobytes(), []).append(name)
    return [members for members in groups.values() if len(members) > 1]


def point_scores(mae, names):
    return {
        method: {"mae": float(mae[j]), "rank": int(1 + np.sum(mae < mae[j]))}
        for j, method in enumerate(names)
    }


def compare(values, actual, names, nominee, draws, seed):
    index = names.index(nominee)
    errors = np.abs(values - actual[:, None])
    mae = errors.mean(axis=0)
    scores = point_scores(mae, names)
    others = np.arange(len(names)) != index
    distinct = np.any(values != values[:, [index]], axis=0)
    # Pair all methods on the very same genes. A gene occurs once per site.
    gaps = errors - errors[:, [index]]
    rng = np.random.default_rng(seed)
    n = len(actual)
    replicates = np.empty((draws, len(names)))
    for start in range(0, draws, 64):
        end = min(start + 64, draws)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=end - start)
        replicates[start:end] = weights @ gaps / n
    intervals = np.quantile(replicates, [0.025, 0.975], axis=0)
    for j, method in enumerate(names):
        scores[method]["gap_vs_nominee"] = float(mae[j] - mae[index])
        scores[method]["gap_interval_95"] = intervals[:, j].tolist()

    def competition(mask):
        j = np.flatnonzero(mask)[np.argmin(mae[mask])]
        best_draw = np.min(replicates[:, mask], axis=1)
        return {
            "point_strongest": names[j],
            "point_gap_vs_nominee": float(mae[j] - mae[index]),
            "interval_95": np.quantile(best_draw, [0.025, 0.975]).tolist(),
            "fraction_of_draws_with_strict_gain": float(np.mean(best_draw > 0)),
        }

    ties = {}
    for name, value in zip(names, mae, strict=True):
        ties.setdefault(value, []).append(name)
    return {
        "cases": n,
        "draws": draws,
        "seed": seed,
        "nominee": scores[nominee],
        "all_competitors": competition(others),
        "distinct_competitors": competition(distinct) if distinct.any() else None,
        "exact_prediction_aliases": exact_aliases(values, names),
        "tie_groups_by_point_mae": [v for v in ties.values() if len(v) > 1],
        "methods": scores,
    }


def run(files, draws):
    banks = []
    for name in INPUTS:
        with np.load(io.BytesIO(files[name]), allow_pickle=False) as archive:
            banks.append(dict(archive))
    genes, sites, folds, coverage, names, values, actual = join(banks)
    reports = {}
    gene_sets = []
    for j, site in enumerate(sorted(set(sites))):
        mask = sites == site
        gene_sets.append(set(genes[mask]))
        if len(gene_sets[-1]) != mask.sum():
            raise ValueError("Repeated gene within a receiving laboratory")
        reports[site] = compare(
            values[mask], actual[mask], names, NOMINEE, draws, 590700 + j
        )
        for key, strata in (("folds", folds), ("external_rate_coverage", coverage)):
            groups = {}
            for k in sorted(set(strata[mask])):
                rows = mask & (strata == k)
                mae = np.abs(values[rows] - actual[rows, None]).mean(axis=0)
                groups[str(k)] = {
                    "genes": int(rows.sum()),
                    "methods": point_scores(mae, names),
                }
            reports[site][key] = groups
    return {
        "scope": "Development on calibration genes only. Four gene-disjoint folds, shared across receiving sites; no refit during paired gene bootstrap.",
        "measure": "Mean absolute error in measured four-hour labeled mature RNA fraction. Rival MAE minus nominee MAE is positive when the nominee is better. Competitor is reselected within each bootstrap draw.",
        "nominee": NOMINEE,
        "methods": len(names),
        "site_gene_pairs": len(genes),
        "unique_genes": len(set(genes)),
        "genes_observed_at_both_sites": len(set.intersection(*gene_sets)),
        "coverage_definition": "0, 1 or 2 independent historical rate sources with a mapped eligible rate for that gene (Yale, Vienna). All eligible genes receive all forecasts.",
        "exact_prediction_aliases_all_cases": exact_aliases(values, names),
        "sites": reports,
        "input_sha256": {
            name: hashlib.sha256(files[name]).hexdigest() for name in INPUTS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "calibration",
        help="Calibration-only repro directory or '-' for an input tar stream",
    )
    parser.add_argument("--draws", type=int, default=16384)
    args = parser.parse_args()
    if args.calibration == "-":
        files = {}
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as archive:
            for member in archive:
                if (
                    member.name not in INPUTS
                    or member.name in files
                    or not member.isfile()
                ):
                    raise ValueError("Unexpected calibration archive member")
                files[member.name] = archive.extractfile(member).read()
    else:
        files = {name: (Path(args.calibration) / name).read_bytes() for name in INPUTS}
    print(json.dumps(run(files, args.draws), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
