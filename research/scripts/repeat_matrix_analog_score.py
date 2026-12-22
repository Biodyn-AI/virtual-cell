"""Nominate, seal and evaluate archive-based assay reconstruction across two labs."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_matrix_analog import arrays, combine
from repeat_matrix_data import file_digest
from repeat_matrix_score import draw_scores, pair_weights

SITES = ("FF", "FG")
METHODS = ("foundation", "classical", "legacy", "boosted", "tabdpt")


def choose(errors):
    labels = sorted(set.intersection(*(set(bank) for bank in errors.values())))
    ratio = {k: max(v[k] / v["global/median"] for v in errors.values()) for k in labels}
    return dict(
        nominee=min(labels, key=ratio.get),
        worst_site_relative_mae=ratio,
        development_mae=errors,
    )


def load(root, stage, site):
    _, _, anchors, _, ids, groups, y = arrays(root, site, stage)
    folder = root / "analog" / stage
    predictions = {}
    fingerprints = {}
    for method in (
        METHODS if stage == "development" else (*METHODS, "kumo", "recorded")
    ):
        path = folder / f"{site}_{method}.npz"
        with np.load(path) as bank:
            assert np.array_equal(bank["ids"], ids) and np.array_equal(
                bank["anchors"], anchors
            )
            assert set(predictions).isdisjoint(bank["names"]) and len(
                set(bank["names"])
            ) == len(bank["names"])
            assert (
                bank["values"].shape == (len(ids), len(bank["names"]))
                and np.isfinite(bank["values"]).all()
            )
            predictions.update(zip(bank["names"], bank["values"].T))
        fingerprints[str(path.relative_to(root / "analog"))] = file_digest(path)
    predictions.update(combine(predictions))
    predictions["blend/region_tabdpt"] = (
        predictions["region/median"] + predictions["tabdpt/median"]
    ) / 2
    return ids, groups, y, predictions, fingerprints


def nominate(root):
    errors = {}
    fingerprints = {}
    for site in SITES:
        _, pair, y, bank, digests = load(root, "development", site)
        errors[site] = {
            k: float(np.average(abs(y - v), weights=pair_weights(pair)))
            for k, v in bank.items()
        }
        fingerprints.update(digests)
    save_immutable(
        root / "analog/nomination.json", {**choose(errors), "inputs": fingerprints}
    )


def save_immutable(path, payload):
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError(f"{path.name} changed after freeze")
        return
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def seal(root):
    nominate(root)
    folder = root / "analog"
    hashes = {}
    for site in SITES:
        _, _, _, _, digests = load(root, "confirmation", site)
        hashes[site] = {
            **digests,
            **{
                name: file_digest(folder / name)
                for name in (
                    "nomination.json",
                    f"{site}_inputs.npz",
                    f"{site}_roster.csv.gz",
                )
            },
        }
    save_immutable(folder / "release.json", hashes)


def summarize(bank, y, frame, nominee, draws):
    labels = list(bank)
    idx = labels.index(nominee)
    peers = np.array([i for i in range(len(labels)) if i != idx])
    good = np.isfinite(y)
    pair, cell, expt, plate = [
        frame[k][good] for k in ("pair", "line", "experiment", "plate")
    ]
    errors = np.abs(np.column_stack(list(bank.values()))[good] - y[good, None])
    mae = np.average(errors, axis=0, weights=pair_weights(pair))
    best = peers[np.argmin(mae[peers])]
    centered = (errors - errors[:, idx, None]).astype("float32")
    sensitivities = {}
    for name, clusters in [
        ("pair", []),
        ("pair_line", [cell]),
        ("pair_plate", [np.char.add(np.char.add(expt, "/"), plate)]),
        ("pair_line_experiment", [cell, expt]),
    ]:
        draws_mae = draw_scores(centered, pair, clusters, draws)
        gain = draws_mae[:, peers].min(1)
        sensitivities[name] = np.quantile(gain, [0.025, 0.975]).tolist()
    each = np.quantile(draws_mae, [0.025, 0.975], axis=0)
    return dict(
        nominee=nominee,
        issued=len(y),
        scored=int(good.sum()),
        pairs=len(set(pair)),
        lines=len(set(cell)),
        experiments=len(set(expt)),
        methods=len(labels),
        mae=float(mae[idx]),
        rank=int((mae < mae[idx] - 1e-10).sum() + 1),
        best=labels[best],
        best_mae=float(mae[best]),
        gain=float(mae[best] - mae[idx]),
        joint95=sensitivities["pair_line_experiment"],
        sequence_lower=float(np.quantile(gain, 0.05 / (12 * 13))),
        all_intervals=sensitivities,
        draws=draws,
        scores={
            k: dict(
                mae=float(mae[j]),
                gain_to_nominee=float(mae[j] - mae[idx]),
                ci95=each[:, j].tolist(),
            )
            for j, k in enumerate(labels)
        },
    )


def score(root, draws):
    seal(root)
    folder = root / "analog"
    candidate = json.loads((folder / "nomination.json").read_text())["nominee"]
    summaries = {}
    for site in SITES:
        ids, _, _, bank, _ = load(root, "confirmation", site)
        truth = np.load(folder / f"{site}_truth.npz")
        assert np.array_equal(truth["ids"], ids)
        inputs = np.load(folder / f"{site}_inputs.npz")
        assert np.array_equal(inputs["ids"], ids)
        summary = summarize(bank, truth["y"], inputs, candidate, draws)
        if summary["sequence_lower"] > 0 and draws < 30000:
            summary = summarize(bank, truth["y"], inputs, candidate, 30000)
        prior = np.load(root / f"{site}_inputs.npz")
        fresh_run = ~np.isin(inputs["experiment"], prior["experiment"])
        if fresh_run.any():
            sub = {k: v[fresh_run] for k, v in bank.items()}
            labels = {
                k: inputs[k][fresh_run] for k in ("pair", "line", "experiment", "plate")
            }
            summary["new_experiment_sensitivity"] = summarize(
                sub, truth["y"][fresh_run], labels, candidate, draws
            )
        else:
            summary["new_experiment_sensitivity"] = {
                "issued": 0,
                "reason": "Every new plate shares an experimental run ID with the archive.",
            }
        summaries[site] = summary
        print(
            site,
            summary["rank"],
            summary["mae"],
            summary["best"],
            summary["gain"],
            summary["joint95"],
            flush=True,
        )
    (folder / "scores.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("nominate", "seal", "score"))
    p.add_argument("--draws", type=int, default=6000)
    a = p.parse_args()
    if a.action == "score":
        score(a.root, a.draws)
    elif a.action == "seal":
        seal(a.root)
    else:
        nominate(a.root)
