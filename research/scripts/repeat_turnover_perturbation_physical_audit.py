"""Audit signed retention effects using physical donor and culture identities."""

import argparse
import itertools
import json
import statistics
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json
from scipy.stats import spearmanr

F45 = "2026-12-07-repeat-turnover-perturbation"
F48 = F45 + "-external"
ORIGINAL = "2026-12-07-repeat-turnover-cambridge-nagoya"
PAIRS = {
    "cambridge": ("cambridge", "cambridge_gc7"),
    "nagoya": ("nagoya", "nagoya_ko"),
    "swiss": ("swiss_memory", "swiss_memory_active"),
    "dundee": ("dundee_vehicle", "dundee_oht"),
}


def positions(labels):
    out = {str(label): i for i, label in enumerate(labels)}
    if len(out) != len(labels):
        raise ValueError("duplicate physical or gene identity")
    return out


def arm_rows(control, treated, field, calibration):
    """Align the same gene in both arms and match donors by name despite row permutations."""
    arms = (control, treated)
    role = [dict(zip(arm["ids"], arm["anchor"], strict=True)) for arm in arms]
    genes = sorted(role[0].keys() & role[1].keys())
    if any(role[0][g] != role[1][g] for g in genes):
        raise ValueError("Calibration and query intersect across arms")
    genes = [g for g in genes if role[0][g] == calibration]
    physical = sorted(control["physical"])
    aligned = []
    for arm in arms:
        idx, samples = positions(arm["ids"]), positions(arm["physical"])
        if set(samples) != set(physical):
            raise ValueError("Different physical labels between conditions")
        if np.isfinite(arm[field][arm["anchor"] != calibration]).any():
            raise ValueError("A forbidden late observation is present")
        aligned.append(
            arm[field][np.ix_([idx[g] for g in genes], [samples[d] for d in physical])]
        )
    return genes, *aligned


def finite_median(values):
    observed = [v for v in values if np.isfinite(v)]
    return statistics.median(observed) if observed else np.nan


def physical_effects(control, treated, paired):
    primary = np.array(
        [
            finite_median(y) - finite_median(x)
            for x, y in zip(control, treated, strict=True)
        ]
    )
    if not paired:
        return primary, None, None, None
    effects = treated - control
    counts = np.isfinite(effects).sum(1).tolist()
    within = np.array([finite_median(row) for row in effects])
    return primary, within, counts, effects


def repeat_comparisons(control, treated, matched, physical):
    pairs = list(itertools.product(range(control.shape[1]), range(treated.shape[1])))
    if matched:
        pairs = [(i, j) for i, j in pairs if i == j]
    records = []
    for (a, b), (c, d) in itertools.combinations(pairs, 2):
        if a == c or b == d:
            continue
        x, y = treated[:, b] - control[:, a], treated[:, d] - control[:, c]
        ok = np.isfinite(x) & np.isfinite(y)
        rank = None
        if ok.sum() >= 3 and np.ptp(x[ok]) and np.ptp(y[ok]):
            rank = float(spearmanr(x[ok], y[ok]).statistic)
        records.append(
            {
                "reference_cultures": [physical[a], physical[c]],
                "perturbed_cultures": [physical[b], physical[d]],
                "genes": int(ok.sum()),
                "spearman": rank,
                "mean_absolute_difference": float(abs(x[ok] - y[ok]).mean())
                if ok.any()
                else None,
            }
        )
    return records


def metrics(values, target, methods, allowed):
    use = np.isfinite(target) & allowed
    if not use.any():
        return {}
    if not np.isfinite(values[use]).all():
        raise ValueError("Missing forecast in sealed bank")
    return {
        name: {
            "mae": statistics.fmean(
                abs(a - y) for a, y in zip(v[use], target[use], strict=True)
            ),
            "bias": statistics.fmean(
                a - y for a, y in zip(v[use], target[use], strict=True)
            ),
        }
        for name, v in zip(methods, values.T, strict=True)
    }


def run(analysis, site, stage):
    root = analysis / (F48 if site in ("swiss", "dundee") else F45)
    source = root if root.name == F48 else analysis / ORIGINAL
    calibration = stage == "calibration"
    if not calibration:
        if root.name == F48:
            from repeat_turnover_perturbation_external_score import verify_release

            verify_release(root)
        signed = json.loads((root / "release.json").read_text())
        official = json.loads((root / "scores.json").read_text())
        bank = root / "models" / (site + "_issued.npz")
        if (
            official["release_sha256"] != digest(root / "release.json")
            or digest(bank) != signed["files"][str(bank.relative_to(root))]
        ):
            raise ValueError("Changed forecasts or official scores")
    arms = []
    for arm in PAIRS[site]:
        with np.load(source / (arm + "_local.npz")) as local:
            arrays = {k: local[k] for k in ("ids", "anchor", "physical", "late_cal")}
        if not calibration:
            with np.load(source / (arm + "_truth.npz")) as truth:
                rows, cultures = positions(truth["ids"]), positions(truth["physical"])
                arrays["late"] = truth["late"][
                    np.ix_(
                        [rows[g] for g in arrays["ids"]],
                        [cultures[d] for d in arrays["physical"]],
                    )
                ]
        arms.append(arrays)
    genes, c, t = arm_rows(*arms, "late_cal" if calibration else "late", calibration)
    physical = sorted(arms[0]["physical"].tolist())
    matched = site == "swiss"
    primary, within, counts, _ = physical_effects(c, t, matched)
    observed = np.isfinite(primary)
    report = {
        "site": site,
        "role": stage,
        "enrolled": len(genes),
        "observed": int(observed.sum()),
        "physical": physical,
        "disjoint_repeats": repeat_comparisons(c, t, matched, physical),
    }
    if not calibration:
        with np.load(bank) as sealed:
            rows = positions(sealed["ids"])
            if set(genes) != set(rows):
                raise ValueError("Sealed and eligible query genes differ")
            values, names = (
                sealed["values"][[rows[g] for g in genes]],
                sealed["names"].tolist(),
            )
        full = official["sites"][site]
        independent = metrics(values, primary, names, observed)
        if set(names) != set(full["all_scores"]) or full["observed"] != observed.sum():
            raise ValueError("Official field size or coverage differs")
        discrepancy = max(
            abs(v[k] - full["all_scores"][m][k])
            for m, v in independent.items()
            for k in ("mae", "bias")
        )
        if discrepancy > 1e-12:
            raise ValueError("Official physical scores differ")
        report.update(primary=independent, maximum_score_discrepancy=discrepancy)
    if matched:
        report["same_donors_in_both_arms_among_observed"] = {
            str(k): int((observed & (np.array(counts) == k)).sum())
            for k in range(len(physical) + 1)
        }
        keep = [i for i, d in enumerate(physical) if d != "DoXY"]
        _, without_xy, _, _ = physical_effects(c[:, keep], t[:, keep], True)
        for label, target, ok in (
            ("one_pair", within, observed),
            ("two_pairs", within, np.array(counts) >= 2),
            ("exclude_DoXY", without_xy, observed),
        ):
            use = ok & np.isfinite(target)
            report[label] = {
                "genes": int(use.sum()),
                "mean_abs_primary_difference": float(
                    abs(primary[use] - target[use]).mean()
                )
                if use.any()
                else None,
            }
            if not calibration:
                report[label]["all_models"] = metrics(values, target, names, use)
    dest = root / "checks" / (site + "_" + stage + "_physical_effects.json")
    save_json(dest, report)
    print(
        site,
        stage,
        report["observed"],
        report.get("same_donors_in_both_arms_among_observed", ""),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("analysis", type=Path)
    cli.add_argument("site", choices=PAIRS)
    cli.add_argument("stage", choices=("calibration", "held"))
    args = cli.parse_args()
    run(args.analysis, args.site, args.stage)
