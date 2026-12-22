"""Issue and test one archival-selected predictor on two rich NCI matrix panels."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_matrix_analog_score import load as analog_bank
from repeat_matrix_analog_score import save_immutable
from repeat_matrix_data import file_digest
from repeat_matrix_score import draw_scores, pair_weights

SITES = ("FF", "FG")
RICH_BANKS = ("classical", "direct", "expected", "interaction_coons")
REFERENCE = "tabicl/direct/original/median"
FAMILY_LOWER = 0.05 / (13 * 14)


def blends(predictions):
    new = {}
    for target in ("expected", "interaction_coons"):
        for orient in ("original", "averaged"):
            corrected = predictions[f"tabicl/{target}/{orient}/median"]
            direct = predictions[f"tabicl/direct/{orient}/median"]
            for name, other in (
                ("direct", direct),
                ("trees", predictions["trees/average"]),
            ):
                new[f"blend/{target}/{orient}/{name}"] = (corrected + other) / 2
    return new


def ablations(rich):
    new = {}
    direct_trees = (rich["extra/direct"] + rich["boost/direct"]) / 2
    direct = rich["tabicl/direct/averaged/median"]
    corrected = rich["tabicl/interaction_coons/averaged/median"]
    new["ablation/direct_tabicl_same_trees"] = (direct + rich["trees/average"]) / 2
    new["ablation/corrected_tabicl_direct_trees"] = (corrected + direct_trees) / 2
    new["ablation/direct_tabicl_direct_trees"] = (direct + direct_trees) / 2
    return new


def rich_bank(root, site, stage):
    folder = root / "monotherapy" / stage
    inp = folder / f"{site}_inputs.npz"
    with np.load(inp) as z:
        ids, anchors, pair = z["ids"], z["anchors"], z["pairs"]
        if (stage == "development") != ("yq" in z):
            raise ValueError(
                "Invalid separation of development and confirmation outcomes"
            )
        observed = z["yq"] if stage == "development" else None
    predictions = {}
    paths = [inp]
    for name in RICH_BANKS:
        path = folder / f"{site}_{name}.npz"
        # The GPU copy is an independent hardware check. Select on the same
        # CPU implementation used for all four canonical site/stage banks.
        if site == "FF" and stage == "development" and name == "direct":
            path = folder / "FF_direct_reference.npz"
        paths.append(path)
        with np.load(path) as bank:
            labels = bank["names"].tolist()
            if not np.array_equal(ids, bank["ids"]) or not np.array_equal(
                anchors, bank["anchors"]
            ):
                raise ValueError(
                    f"{path.name} uses different held or calibration roles"
                )
            if len(set(labels)) != len(labels) or not set(labels).isdisjoint(
                predictions
            ):
                raise ValueError(f"{path.name} repeated method names")
            v = bank["values"]
            if v.shape != (len(ids), len(labels)) or not np.isfinite(v).all():
                raise ValueError(f"{path.name} incomplete predictions")
            predictions.update(zip(labels, v.T))
    predictions.update(blends(predictions))
    checksums = {str(p.relative_to(root)): file_digest(p) for p in paths}
    return ids, pair, observed, predictions, checksums


def selection_errors(bank, observed, pair):
    return {
        k: float(np.average(abs(v - observed), weights=pair_weights(pair)))
        for k, v in bank.items()
    }


def select(errors):
    labels = sorted(set(errors["FF"]).intersection(errors["FG"]))
    if set(labels) != set(errors["FF"]) or set(labels) != set(errors["FG"]):
        raise ValueError("Different receiving banks")
    normalized = {k: max(v[k] / v[REFERENCE] for v in errors.values()) for k in labels}
    return {
        "nominee": min(labels, key=normalized.get),
        "worst_receiver_relative_mae": normalized,
        "development_mae": errors,
    }


def nominate(root):
    errors, paths = {}, {}
    for site in SITES:
        _, pair, observed, bank, digests = rich_bank(root, site, "development")
        errors[site] = selection_errors(bank, observed, pair)
        paths.update(digests)
    choice = {**select(errors), "inputs": paths}
    save_immutable(root / "monotherapy/nomination.json", choice)
    return choice


def joined(root, site):
    ids, pair, _, rich, digests = rich_bank(root, site, "confirmation")
    lid, lp, hidden, rivals, other_digests = analog_bank(root, "confirmation", site)
    if (
        hidden is not None
        or not np.array_equal(lid, ids)
        or not np.array_equal(lp, pair)
    ):
        raise ValueError("Richer and eight-neighbor panels differ")
    # Matched post-selection controls isolate the correction in each branch.
    # Their inputs and estimator settings equal those of the selected procedure.
    rich.update(ablations(rich))
    adapted = root / "monotherapy/confirmation" / f"{site}_decrease.npz"
    with (
        np.load(adapted) as baseline,
        np.load(root / "monotherapy/confirmation" / f"{site}_inputs.npz") as inputs,
    ):
        if not np.array_equal(ids, baseline["ids"]) or not np.array_equal(
            inputs["anchors"], baseline["anchors"]
        ):
            raise ValueError("DECREASE adaptation uses different rows")
        labels = [
            "decrease_adaptation/" + v
            for v in ("factorization", "boosting", "ensemble")
        ]
        estimates = baseline["values"]
        if (
            labels != baseline["names"].tolist()
            or estimates.shape != (len(ids), 3)
            or not np.isfinite(estimates).all()
        ):
            raise ValueError("Incomplete DECREASE adaptation bank")
        rich.update(zip(labels, estimates.T))
    digests[str(adapted.relative_to(root))] = file_digest(adapted)
    rich.update({"eight_neighbors/" + k: v for k, v in rivals.items()})
    digests.update({"analog/" + k: v for k, v in other_digests.items()})
    return ids, rich, digests


def seal(root):
    candidate = nominate(root)
    folder = root / "monotherapy"
    hashes = {
        str((folder / "nomination.json").relative_to(root)): file_digest(
            folder / "nomination.json"
        )
    }
    bank_counts = {}
    for site in SITES:
        ids, bank, digests = joined(root, site)
        if candidate["nominee"] not in bank:
            raise ValueError("Selected method absent")
        hashes.update(digests)
        bank_counts[site] = {"methods": len(bank), "matrices": len(ids)}
    for path in (
        folder / "frozen_plan.md",
        folder / "implementation_plan.md",
        folder / "ablation_plan.md",
        folder / "decrease_plan.md",
    ):
        hashes[str(path.relative_to(root))] = file_digest(path)
    receipt = {"nominee": candidate["nominee"], "sites": bank_counts, "inputs": hashes}
    save_immutable(folder / "release.json", receipt)
    return receipt


def summarize(bank, y, inputs, nominee, draws):
    good = np.isfinite(y)
    names = list(bank)
    idx = names.index(nominee)
    rival = np.array([i for i in range(len(names)) if i != idx])
    short = np.array(
        [i for i, m in enumerate(names) if m.startswith("eight_neighbors/")]
    )
    obs = y[good]
    loss = np.abs(np.column_stack(list(bank.values()))[good] - obs[:, None])
    pair, cell, expt, plate = (
        inputs[k][good] for k in ("pair", "line", "experiment", "plate")
    )
    weighted = pair_weights(pair)
    error = np.average(loss, axis=0, weights=weighted)
    best = int(rival[np.argmin(error[rival])])
    centered = (loss - loss[:, idx, None]).astype("float32")
    sensitivities = {}
    for role, clusters in (
        ("pairs", []),
        ("pairs_plates", [np.char.add(np.char.add(expt, "/"), plate)]),
        ("pairs_lines_experiments", [cell, expt]),
    ):
        sample = draw_scores(centered, pair, clusters, draws)
        sensitivities[role] = np.quantile(
            sample[:, rival].min(1), [0.025, 0.975]
        ).tolist()
    outer = sample[:, rival].min(1)
    family_lower = float(np.quantile(outer, FAMILY_LOWER))
    fixed = np.quantile(sample, [0.025, 0.975], axis=0)
    omissions = {}
    if family_lower > 0 and draws >= 30000:
        for unit, groups in (("line", cell), ("experiment", expt)):
            gains = []
            for g in np.unique(groups):
                keep = groups != g
                remaining = np.average(
                    centered[keep], axis=0, weights=pair_weights(pair[keep])
                )
                gains.append(float(remaining[rival].min()))
            omissions[unit] = [min(gains), max(gains)]
    return {
        "nominee": nominee,
        "methods": len(names),
        "issued": len(y),
        "scored": int(good.sum()),
        "n_pairs": len(set(pair)),
        "n_lines": len(set(cell)),
        "n_experiments": len(set(expt)),
        "n_physical_plates": len(set(zip(expt, plate))),
        "rank": int((error < error[idx] - 1e-10).sum() + 1),
        "mae": float(error[idx]),
        "best": names[best],
        "best_mae": float(error[best]),
        "gain": float(error[best] - error[idx]),
        "sequential_lower": family_lower,
        "sequence_tail": FAMILY_LOWER,
        "reselected_intervals": sensitivities,
        "best_eight_neighbor": names[short[np.argmin(error[short])]],
        "gain_over_best_eight_neighbor": float(error[short].min() - error[idx]),
        "reselected_eight_neighbor95": np.quantile(
            sample[:, short].min(1), [0.025, 0.975]
        ).tolist(),
        "draws": draws,
        "positive_omissions": omissions,
        "method_scores": {
            k: {
                "mae": float(error[i]),
                "gain_relative_to_nominee": float(error[i] - error[idx]),
                "joint95": fixed[:, i].tolist(),
            }
            for i, k in enumerate(names)
        },
    }


def score(root, draws):
    receipt = seal(root)
    output = {}
    for site in SITES:
        ids, bank, _ = joined(root, site)
        with (
            np.load(root / "analog" / f"{site}_truth.npz") as truth,
            np.load(root / "analog" / f"{site}_inputs.npz") as design,
        ):
            if not np.array_equal(ids, truth["ids"]) or not np.array_equal(
                ids, design["ids"]
            ):
                raise ValueError("Unexpected withheld records or source order")
            output[site] = summarize(
                bank, truth["y"], design, receipt["nominee"], draws
            )
            if output[site]["sequential_lower"] > 0 and draws < 30000:
                output[site] = summarize(
                    bank, truth["y"], design, receipt["nominee"], 30000
                )
    save_immutable(root / "monotherapy/scores.json", output)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["nominate", "seal", "score"])
    cli.add_argument("--draws", type=int, default=6000)
    args = cli.parse_args()
    if args.action == "score":
        score(args.root, args.draws)
    elif args.action == "seal":
        seal(args.root)
    else:
        print(nominate(args.root)["nominee"])
