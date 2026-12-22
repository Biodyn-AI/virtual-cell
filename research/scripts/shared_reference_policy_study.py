"""Measure reference acquisition on fixed held biological units across unlike prediction tasks."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from vhcell.shared_reference_policy import fit_weight

POLICIES = (
    "nominated",
    "fallback",
    "half",
    "choose_endpoint",
    "unshrunk",
    "shrunk",
    "choose_bank",
)


def order_for_split(ids, split):
    """The same physical ID receives the same ordering across repeated measurements and conditions."""
    return np.array(
        sorted(
            range(len(ids)),
            key=lambda i: hashlib.sha256(
                f"shared-reference-v1/{split}/{ids[i]}".encode()
            ).digest(),
        )
    )


def evaluate(saved, meta, n_splits=128):
    units, curve, bank, names, measurements = (
        saved[k] for k in ("units", "curve", "bank", "methods", "measurements")
    )
    if len(set(units)) != len(units) or len(units) <= 16:
        raise ValueError("Insufficient independent receiving units")
    if not np.isfinite(curve).all() or not np.isfinite(bank).all():
        raise ValueError("Invalid risks")
    budgets = (4, 8, 16)
    risks = np.empty((len(budgets), n_splits, len(POLICIES)))
    selected_weights = np.empty((len(budgets), n_splits))
    cost = np.empty_like(selected_weights)
    oracle = []
    identities = []
    selected = []
    for s in range(n_splits):
        order = order_for_split(units, s)
        test = order[16:]
        hold = order[:16]
        assert set(units[test]).isdisjoint(units[hold])
        out = curve[test].mean(0)
        bench = bank[:, test].mean(1)
        oracle.append(float(bench.min()))
        identities.append(hold.tolist())
        per_split = []
        for j, b in enumerate(budgets):
            ref = hold[:b]
            ref_curve = curve[ref]
            weights = ref_curve.mean(0)
            end = (
                0
                if weights[0] < weights[-1]
                else 100 if weights[-1] < weights[0] else 50
            )
            x = int(round(100 * fit_weight(ref_curve, False)))
            w = int(round(100 * fit_weight(ref_curve)))
            br = bank[:, ref].mean(1)
            near = np.flatnonzero(np.isclose(br, br.min(), rtol=1e-12, atol=1e-14))
            ix = min(near, key=lambda i: names[i])
            per_split.append(int(ix))
            risks[j, s] = [
                out[100],
                out[0],
                out[50],
                out[end],
                out[x],
                out[w],
                bench[ix],
            ]
            selected_weights[j, s] = w / 100
            cost[j, s] = measurements[ref].sum()
        selected.append(per_split)
    stats = {}
    for j, b in enumerate(budgets):
        table = risks[j]
        mean = table.mean(0)
        ci = POLICIES.index("shrunk")
        rivals = [i for i in range(len(POLICIES)) if i != ci]
        strong = min(rivals, key=lambda i: mean[i])
        better = table[:, strong] - table[:, ci]
        adverse = table[:, 0] - table[:, ci]
        stats[str(b)] = {
            "risk": dict(zip(POLICIES, mean.tolist())),
            "best_other_policy": POLICIES[strong],
            "gain_to_best_other": float(mean[strong] - mean[ci]),
            "gain_to_nominated": float(adverse.mean()),
            "acquisition_p10_p90_gain_to_nominated": np.quantile(
                adverse, [0.1, 0.9]
            ).tolist(),
            "acquisition_p10_p90_to_best_other": np.quantile(
                better, [0.1, 0.9]
            ).tolist(),
            "fraction_splits_winning_best_fixed_policy": float(np.mean(better > 0)),
            "weight_on_nominated": float(selected_weights[j].mean()),
            "mean_reference_measurements": float(cost[j].mean()),
            "tested_units": len(units) - 16,
        }
    summary = {
        "meta": meta,
        "budget": stats,
        "hindsight_best_bank_method_mean_mae": float(np.mean(oracle)),
    }
    trace = {
        "units": units,
        "methods": names,
        "policies": POLICIES,
        "budgets": budgets,
        "reference_order": identities,
        "selected_bank_index": selected,
        "weight": selected_weights,
        "risk": risks,
        "measurements": cost,
    }
    return summary, trace


def run(folder):
    meta = json.loads((folder / "cohorts.json").read_text())
    stats = {}
    for name, m in meta.items():
        path = folder / (name + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != m["loss_sha256"]:
            raise ValueError("Loss file changed " + name)
        with np.load(path) as arrays:
            stats[name], trace = evaluate(arrays, m)
        np.savez_compressed(folder / (name + "_splits.npz"), **trace)
    (folder / "scores.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
