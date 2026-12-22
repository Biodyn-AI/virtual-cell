"""Verify every issued grid and score its missing center with paired acquisition uncertainty."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_matrix_data import SITES, file_digest

NOMINEE = "foundation/tabicl_equivariant_coons_median"


def pair_weights(pairs):
    _, codes, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    return 1 / counts[codes]


def draw_scores(loss, pairs, clusters, draws):
    rng = np.random.default_rng(20261207)
    basic = pair_weights(pairs).astype("float32")
    factors = []
    for group in [pairs, *clusters]:
        distinct, code = np.unique(group, return_inverse=True)
        factors.append((len(distinct), code))
    output = []
    for start in range(0, draws, 40):
        n = min(40, draws - start)
        weights = np.broadcast_to(basic, (n, len(basic))).copy()
        for size, code in factors:
            counts = rng.multinomial(size, np.full(size, 1 / size), size=n).astype(
                "float32"
            )
            weights *= counts[:, code]
        totals = weights.sum(1)
        valid = totals > 0
        output.append((weights[valid] @ loss) / totals[valid, None])
    return np.concatenate(output)


def load_banks(root, site):
    paths = {}
    with np.load(root / f"{site}_inputs.npz") as inputs:
        ids = inputs["ids"]
        role = inputs["anchor"]
        ok = np.isfinite(inputs["x"]).all(1)
        train = ids[role & ok & np.isfinite(inputs["y"])]
        query = ids[(~role) & ok]
        if np.isfinite(inputs["y"][~role]).any():
            raise ValueError("Disclosed target")
    candidates = {}
    for group in ("statistical", "boosting", "foundation"):
        receipt = root / f"{site}_{group}.sha256"
        for line in receipt.read_text().splitlines():
            checksum, filename = line.split()
            if file_digest(root / filename) != checksum:
                raise ValueError(f"Changed sealed file {filename}")
            paths[filename] = checksum
        path = root / f"{site}_{group}.npz"
        with np.load(path) as bank:
            if not np.array_equal(train, bank["anchors"]) or not np.array_equal(
                query, bank["ids"]
            ):
                raise ValueError("Forecast or calibration rows differ")
            if len(set(bank["names"])) != len(bank["names"]):
                raise ValueError("Duplicate method")
            for name, col in zip(bank["names"], bank["values"].T):
                candidates[group + "/" + str(name)] = col.astype(float)
    if not all(np.isfinite(v).all() for v in candidates.values()):
        raise ValueError("Invalid prediction")
    direct = candidates["foundation/tabicl_equivariant_direct_median"]
    residual = candidates[NOMINEE]
    boosted = candidates["boosting/boosted_average"]
    conventional = candidates["statistical/tree_average"]
    candidates["blend/direct_boosted"] = (direct + boosted) / 2
    candidates["blend/residual_boosted"] = (residual + boosted) / 2
    candidates["blend/direct_residual"] = (direct + residual) / 2
    candidates["blend/foundation_and_trees"] = (
        direct + residual + boosted + conventional
    ) / 4
    return query, candidates, paths


def release(root):
    all_paths = {}
    for site in SITES:
        ids, bank, paths = load_banks(root, site)
        if not len(ids) or NOMINEE not in bank:
            raise ValueError("Missing query or nominee")
        paths[f"{site}_roster.csv.gz"] = file_digest(root / f"{site}_roster.csv.gz")
        all_paths[site] = paths
    (root / "release.json").write_text(json.dumps(all_paths, indent=2) + "\n")


def score(root, site, draws=6000, nominee=NOMINEE):
    ids, bank, _ = load_banks(root, site)
    labels = list(bank)
    with (
        np.load(root / f"{site}_truth.npz") as observed,
        np.load(root / f"{site}_inputs.npz") as inputs,
    ):
        truth = dict(zip(observed["ids"], observed["y"]))
        y = np.array([truth[n] for n in ids])
        ok = np.isfinite(y)
        lookup = {n: i for i, n in enumerate(inputs["ids"])}
        take = np.array([lookup[n] for n in ids[ok]])
        pairs, cell, expt, plates = (
            inputs[k][take] for k in ("pair", "line", "experiment", "plate")
        )
        registered = int((~inputs["anchor"]).sum())
        n_cal = int(
            (
                inputs["anchor"]
                & np.isfinite(inputs["y"])
                & np.isfinite(inputs["x"]).all(1)
            ).sum()
        )
    loss = np.abs(np.column_stack(list(bank.values()))[ok] - y[ok, None])
    avg = np.average(loss, axis=0, weights=pair_weights(pairs))
    who = labels.index(nominee)
    rivals = np.delete(np.arange(len(labels)), who)
    best = int(rivals[np.argmin(avg[rivals])])
    centered = np.asarray(loss - loss[:, who, None], "float32")
    uncertainty = {}
    crossed = None
    for name, groups in (
        ("pair", []),
        ("pair_line", [cell]),
        ("pair_experiment", [expt]),
        ("pair_plate", [np.char.add(np.char.add(expt, "/"), plates)]),
        ("pair_line_experiment", [cell, expt]),
    ):
        sample = draw_scores(centered, pairs, groups, draws)
        worst = sample[:, rivals].min(1)
        uncertainty[name] = dict(
            ci95=np.quantile(worst, [0.025, 0.975]).tolist(),
            ci97_5=np.quantile(worst, [0.0125, 0.9875]).tolist(),
            fixed_ci95=np.quantile(sample[:, best], [0.025, 0.975]).tolist(),
        )
        if name == "pair_line_experiment":
            crossed = sample
    tail = 0.05 / (6 * 7)
    lower = float(np.quantile(crossed[:, rivals].min(1), tail))
    each = np.quantile(crossed, [0.025, 0.975], axis=0)
    return dict(
        registered=registered,
        issued=len(ids),
        scored=int(ok.sum()),
        anchors=n_cal,
        pairs=len(np.unique(pairs)),
        cell_lines=len(np.unique(cell)),
        experiments=len(np.unique(expt)),
        physical_plate_groups=(
            len(np.unique(np.char.add(np.char.add(expt, "/"), plates)))
            if site != "Merck"
            else None
        ),
        methods=len(labels),
        nominated=nominee,
        mae=float(avg[who]),
        rank=int((avg < avg[who] - 1e-12).sum() + 1),
        nearest=labels[best],
        nearest_mae=float(avg[best]),
        gain=float(avg[best] - avg[who]),
        scores={
            name: dict(
                mae=float(v),
                gain_over_nominee=float(avg[j] - avg[who]),
                paired_ci95=each[:, j].tolist(),
            )
            for j, (name, v) in enumerate(zip(labels, avg))
        },
        uncertainty=uncertainty,
        draws=draws,
        tail_probability=tail if site in ("FF", "FG") and nominee == NOMINEE else None,
        prospective_lower=(
            lower if site in ("FF", "FG") and nominee == NOMINEE else None
        ),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["release", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("--draws", type=int, default=6000)
    p.add_argument(
        "--compare",
        choices=["direct_median"],
        help="Recompute all-rival uncertainty for the descriptive direct-median comparison",
    )
    args = p.parse_args(argv)
    if args.compare and args.stage != "score":
        p.error("--compare is defined only for the score stage")
    if args.stage == "release":
        release(args.root)
    else:
        all_scores = {}
        selected = (
            "foundation/tabicl_original_direct_median" if args.compare else NOMINEE
        )
        for site in SITES:
            summary = score(args.root, site, args.draws, selected)
            if (
                site in ("FF", "FG")
                and summary["prospective_lower"] is not None
                and summary["prospective_lower"] > 0
                and args.draws < 30000
            ):
                summary = score(args.root, site, 30000, selected)
            all_scores[site] = summary
            print(
                site,
                summary["rank"],
                summary["mae"],
                summary["nearest"],
                summary["gain"],
                summary["prospective_lower"],
                flush=True,
            )
        name = "all_rivals_direct.json" if args.compare else "scores.json"
        (args.root / name).write_text(
            json.dumps(all_scores, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
