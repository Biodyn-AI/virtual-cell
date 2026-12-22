"""Combine existing gene-disjoint protein forecasts using weights learned in other studies."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def optimal_pair(banks, truths):
    # The breakpoints of the absolute-error objective are the weights where a
    # prediction hits its observed fraction. Their weighted median minimizes it.
    steps, masses = [], []
    for bank, y in zip(banks, truths, strict=True):
        delta = bank[:, 0] - bank[:, 1]
        use = delta != 0
        steps.extend(((y[use] - bank[use, 1]) / delta[use]).tolist())
        masses.extend((np.abs(delta[use]) / len(y)).tolist())
    if not masses:
        return 0.5
    steps, masses = np.array(steps), np.array(masses)
    order = np.argsort(steps)
    cumulative = np.cumsum(masses[order])
    i = np.searchsorted(cumulative, cumulative[-1] / 2)
    return float(np.clip(steps[order[i]], 0, 1))


def simplex_weights(banks, truths):
    values = np.vstack(banks)
    y = np.concatenate(truths)
    # Each donor study contributes the same total loss. Sparse slack variables
    # encode absolute errors without forming a square array over proteins.
    mass = np.concatenate([np.full(len(site), 1 / len(site)) for site in truths])
    inputs = sparse.csr_matrix(values)
    slack = -sparse.eye(len(y), format="csr")
    upper = sparse.vstack(
        [sparse.hstack([inputs, slack]), sparse.hstack([-inputs, slack])], format="csr"
    )
    methods = values.shape[1]
    fit = linprog(
        np.r_[np.zeros(methods), mass],
        A_ub=upper,
        b_ub=np.r_[y, -y],
        A_eq=np.r_[np.ones(methods), np.zeros(len(y))][None, :],
        b_eq=[1.0],
        method="highs",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x[:methods]


def review(folder):
    banks, truths, files, names = {}, {}, {}, None
    for study in ("cambridge", "nagoya", "swiss", "dundee"):
        paths = [
            folder / f"{study}_{suffix}.npz"
            for suffix in ("calibration", "oof", "mixture")
        ]
        for path in paths:
            with path.open("rb") as stream:
                files[path.name] = file_digest(stream, "sha256").hexdigest()
        with (
            np.load(paths[0]) as raw,
            np.load(paths[1]) as old,
            np.load(paths[2]) as new,
        ):
            if not (
                np.array_equal(old["ids"], new["ids"])
                and np.array_equal(old["ids"], raw["ids"])
                and np.array_equal(old["fold"], new["fold"])
            ):
                raise ValueError(
                    f"{study} forecasts differ in row identities or training folds"
                )
            local_names = old["names"].tolist() + new["names"].tolist()
            if names is not None and names != local_names:
                raise ValueError("Method identities differ across studies")
            names = local_names
            banks[study] = np.column_stack([old["values"], new["values"]])
            truths[study] = raw["treated24"]
    pair = [names.index("individual/k2/median"), names.index("direct/forest256")]
    report = {}
    for study, local in banks.items():
        donors = [k for k in banks if k != study]
        donor_banks = [banks[k] for k in donors]
        donor_truth = [truths[k] for k in donors]
        weight = optimal_pair([v[:, pair] for v in donor_banks], donor_truth)
        weights = simplex_weights(donor_banks, donor_truth)
        donor_best = np.argmin(
            np.mean(
                [
                    np.abs(v - y[:, None]).mean(0)
                    for v, y in zip(donor_banks, donor_truth, strict=True)
                ],
                0,
            )
        )
        candidate = "cross_study/pair"
        extensions = {
            candidate: local[:, pair] @ np.array([weight, 1 - weight]),
            "fixed/pair_half": local[:, pair].mean(1),
            "fixed/all_mean": local.mean(1),
            "fixed/all_median": np.median(local, axis=1),
            "cross_study/selected": local[:, donor_best],
            "cross_study/simplex": local @ weights,
        }
        competitors = names + list(extensions)
        all_values = np.column_stack([local, *extensions.values()])
        errors = np.abs(all_values - truths[study][:, None])
        target = competitors.index(candidate)
        gap = errors - errors[:, [target]]
        other = np.arange(len(competitors)) != target
        rng = np.random.default_rng(20261258)
        n = len(errors)
        draws = np.vstack(
            [
                rng.multinomial(n, np.full(n, 1 / n), size=64) @ gap / n
                for _ in range(128)
            ]
        )
        averages = errors.mean(0)
        best = min(np.flatnonzero(other), key=lambda k: averages[k])
        report[study] = {
            "donors": donors,
            "n": n,
            "weight_for_conditional_median": weight,
            "all_method_stacking_weights": dict(
                zip(names, weights.tolist(), strict=True)
            ),
            "donor_selected_method": names[donor_best],
            "nominee": candidate,
            "rank": int(1 + np.sum(averages < averages[target])),
            "exact_nominee_ties": [
                competitors[k]
                for k in np.flatnonzero(
                    other & (all_values == all_values[:, [target]]).all(0)
                )
            ],
            "best_competing_name": competitors[best],
            "gain_vs_best": float(averages[best] - averages[target]),
            "reselected_ci95": np.quantile(
                draws[:, other].min(1), [0.025, 0.975]
            ).tolist(),
            "mae": dict(zip(competitors, averages.tolist(), strict=True)),
            "paired_ci95": dict(
                zip(
                    competitors,
                    np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(),
                    strict=True,
                )
            ),
        }
    with (folder / "transfer_blend_plan.md").open("rb") as f:
        files["transfer_blend_plan.md"] = file_digest(f, "sha256").hexdigest()
    return {
        "scope": "four development assays with a receiving-study-free ensemble weight",
        "sources": files,
        "studies": report,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    opt = cli.parse_args()
    output = review(opt.folder)
    (opt.folder / "transfer_blend_results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    for study, item in output["studies"].items():
        print(
            study,
            item["rank"],
            item["weight_for_conditional_median"],
            item["gain_vs_best"],
            item["reselected_ci95"],
        )
