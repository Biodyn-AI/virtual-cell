"""Independently verify protein-level scores against physical donor and replicate assays."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_controls_review import summarize
from repeat_turnover_external_data import SITES, verify_release


def physical_scores(groups, forecasts, observed, names, nomination, physical):
    who = names.index(nomination)

    def compare(choice, repeats=False):
        if repeats:
            audit = summarize(groups, forecasts, choice)
            n = audit["proteins"]
            mae = np.array(audit["scores"])
        else:
            valid = np.isfinite(choice).any(1)
            n = int(valid.sum())
            observed_mean = np.nanmean(choice[valid], 1)
            errors = np.abs(forecasts[valid] - observed_mean[:, None])
            mae = (
                pd.DataFrame(errors, index=groups[valid])
                .groupby(level=0)
                .mean()
                .mean(0)
                .to_numpy()
            )
        best = min((i for i in range(len(names)) if i != who), key=mae.__getitem__)
        point = {
            "n": n,
            "rank": int(1 + (mae < mae[who] - 1e-12).sum()),
            "best": names[best],
            "gain_vs_best": float(mae[best] - mae[who]),
            "scores": dict(zip(names, mae.tolist())),
        }
        if repeats:
            reference = audit["repeat"]
            if "models" in reference:
                reference["models"] = dict(zip(names, reference["models"]))
            point["physical_repeat"] = reference
        return point

    result = compare(observed, repeats=True)
    result["leave_out"] = {
        label: compare(np.delete(observed, j, axis=1))
        for j, label in enumerate(physical)
    }
    return result


def cluster_interval(forecasts, observed, groups, units, who, draws):
    rng = np.random.default_rng(2026120791)
    genes, first, gene_index = np.unique(groups, return_index=True, return_inverse=True)
    unit_names, unit_index = np.unique(units[first], return_inverse=True)
    if np.any(units != units[first][gene_index]):
        raise ValueError("A gene belongs to more than one designated sampling unit")
    repetitions = rng.multinomial(
        observed.shape[1], np.full(observed.shape[1], 1 / observed.shape[1]), size=draws
    )
    sampled = []
    for dish, count in zip(*np.unique(repetitions, axis=0, return_counts=True)):
        denominators = np.isfinite(observed) @ dish
        valid = denominators > 0
        actual = np.nan_to_num(observed[valid]) @ dish / denominators[valid]
        loss = np.abs(forecasts[valid] - actual[:, None])
        by_gene = (
            pd.DataFrame(loss, index=groups[valid])
            .groupby(level=0)
            .mean()
            .reindex(genes)
        )
        block_sums = np.zeros((len(unit_names), forecasts.shape[1]))
        np.add.at(block_sums, unit_index, np.nan_to_num(by_gene.to_numpy()))
        n = np.bincount(
            unit_index[by_gene.iloc[:, 0].notna()], minlength=len(unit_names)
        )
        for start in range(0, count, 128):
            weight = rng.multinomial(
                len(unit_names),
                np.full(len(unit_names), 1 / len(unit_names)),
                size=min(count - start, 128),
            )
            total = weight @ n
            use = total > 0
            mae = weight[use] @ block_sums / total[use, None]
            sampled.extend((np.delete(mae, who, axis=1).min(1) - mae[:, who]).tolist())
    return {
        "units": len(unit_names),
        "largest_unit": int(np.bincount(unit_index).max()),
        "draws": len(sampled),
        "gain95": np.quantile(sampled, [0.025, 0.975]).tolist(),
        "positive_fraction": float(np.mean(np.array(sampled) > 0)),
    }


def evaluate(root):
    verify_release(root)
    nomination = json.loads((root / "nomination.json").read_text())["nominee"]
    sites = {}
    for site in SITES:
        with np.load(root / "features" / f"{site}.npz") as f:
            held = ~f["anchor"]
            ids, groups, covered = f["ids"][held], f["group"][held], f["eligible"][held]
            complex_unit = f["block"][held]
        with np.load(root / f"{site}_truth.npz") as f:
            positions = pd.Index(f["ids"]).get_indexer(ids)
            if np.any(positions < 0):
                raise ValueError("Missing issued query in experimental projection")
            physical = f["physical"] != ""
            labels = f["physical"][physical].tolist()
            obs = f["late"][positions][:, physical]
        with np.load(root / "forecasts" / f"{site}.npz") as f:
            if not np.array_equal(f["ids"], ids):
                raise ValueError("Issued forecast order differs from frozen roster")
            names, forecast = f["names"].tolist(), f["values"]
        sites[site] = {}
        for stratum, mask in [("all", np.ones(len(ids), bool)), ("covered", covered)]:
            sites[site][stratum] = physical_scores(
                groups[mask], forecast[mask], obs[mask], names, nomination, labels
            )
        good = covered & np.isfinite(obs).any(1)
        sites[site]["covered"]["independent_intervals"] = {
            key: cluster_interval(
                forecast[good],
                obs[good],
                groups[good],
                units[good],
                names.index(nomination),
                16384,
            )
            for key, units in (("gene_dish", groups), ("complex_dish", complex_unit))
        }
    return {"nominee": nomination, "sites": sites}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    (a.root / "controls/independent_results.json").write_text(
        json.dumps(evaluate(a.root), indent=2, allow_nan=False) + "\n"
    )
