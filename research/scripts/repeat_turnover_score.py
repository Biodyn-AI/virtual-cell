"""Score frozen isotope retention forecasts with gene groups and physical dishes."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_turnover import PRIMARY, SECONDARY
from repeat_turnover_data import validate_banks


def grouped_error(pred, obs, groups, counts):
    has = np.isfinite(obs)
    n = has @ counts
    good = n > 0
    target = np.nan_to_num(obs) @ counts
    target[good] /= n[good]
    ng = int(max(groups)) + 1
    total = np.zeros((ng, pred.shape[1]))
    np.add.at(total, groups[good], np.abs(pred[good] - target[good, None]))
    div = np.bincount(groups[good], minlength=ng)
    return np.divide(
        total, div[:, None], out=np.full_like(total, np.nan), where=div[:, None] > 0
    )


def strongest(mae, who):
    return np.delete(mae, who, axis=-1).min(-1) - mae[..., who]


def an_interval(values):
    return np.quantile(values, [0.025, 0.975], axis=0).tolist()


def align(bank, ids, field):
    position = {k: i for i, k in enumerate(bank["ids"])}
    return bank[field][[position[k] for k in ids]]


def score(root, site, budget, draws):
    frame = np.load(root / f"{site}_blind.npz")
    ids = frame["ids"][~frame["anchor"]]
    groups = frame["group"][~frame["anchor"]]
    obs = align(np.load(root / f"{site}_truth.npz"), ids, "late")
    seen = np.isfinite(obs).any(1)
    ids, groups, obs = ids[seen], groups[seen], obs[seen]
    obs = obs[:, np.isfinite(obs).any(0)]
    keys, g = np.unique(groups, return_inverse=True)
    names = []
    banks = []
    for kind in ("project", "controls"):
        bank = np.load(root / kind / f"{site}_{budget}.npz")
        names.extend([kind + "/" + k for k in bank["names"]])
        banks.append(align(bank, ids, "values"))
    pred = np.column_stack(banks)
    who = names.index("project/" + (PRIMARY if budget == "primary" else SECONDARY))
    count = np.ones(obs.shape[1], dtype=int)
    err = grouped_error(pred, obs, g, count)
    point = err.mean(0)
    rng = np.random.default_rng(2026120701)
    # The same acquired dish serves all genes. Each draw uses one shared dish weighting.
    dishweights = rng.multinomial(len(count), count / len(count), size=draws)
    distribution = np.empty((draws, len(names)))
    for w in np.unique(dishweights, axis=0):
        per_gene = grouped_error(pred, obs, g, w)
        observed = np.isfinite(per_gene[:, 0])
        per_gene = np.nan_to_num(per_gene)
        indices = np.flatnonzero((dishweights == w).all(1))
        for start in range(0, len(indices), 128):
            rows = indices[start : start + 128]
            freq = rng.multinomial(
                len(keys), np.full(len(keys), 1 / len(keys)), size=len(rows)
            )
            distribution[rows] = (freq @ per_gene) / (freq @ observed)[:, None]
    difference = strongest(distribution, who)
    best = min((i for i in range(len(names)) if i != who), key=point.__getitem__)
    sensitivity = []
    for d in range(len(count)) if len(count) > 1 else []:
        subset = count.copy()
        subset[d] = 0
        by_dish = np.nanmean(grouped_error(pred, obs, g, subset), axis=0)
        sensitivity.append(
            dict(
                omitted_dish=d + 1,
                nominee_mae=float(by_dish[who]),
                gain=float(strongest(by_dish, who)),
            )
        )
    scores = {}
    for j, k in enumerate(names):
        scores[k] = dict(
            mae=float(point[j]),
            gain_over_nominee=float(point[j] - point[who]),
            paired_ci95=an_interval(distribution[:, j] - distribution[:, who]),
        )
    return dict(
        nominated=names[who],
        mae=float(point[who]),
        rank=int((point < point[who] - 1e-12).sum() + 1),
        methods=len(names),
        strongest=names[best],
        strongest_mae=float(point[best]),
        gain=float(point[best] - point[who]),
        field_ci95=an_interval(difference),
        sequence_lower=float(np.quantile(difference, 0.05 / (2 * 10 * 11))),
        issued=len(seen),
        scored=int(seen.sum()),
        groups=len(keys),
        physical_late_dishes=len(count),
        measured_by_dish=np.isfinite(obs).sum(0).tolist(),
        leave_one_dish_out=sensitivity,
        draws=draws,
        scores=scores,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--draws", type=int, default=6000)
    args = p.parse_args()
    for b in ("primary", "secondary"):
        validate_banks(args.root, b)
    reports = {}
    for site in ("dalian", "munich"):
        for budget in ("primary", "secondary"):
            key = site + "_" + budget
            reports[key] = score(args.root, site, budget, args.draws)
            if reports[key]["sequence_lower"] > 0 and args.draws < 30000:
                reports[key] = score(args.root, site, budget, 30000)
            print(
                key,
                {
                    k: v
                    for k, v in reports[key].items()
                    if k
                    in ("mae", "rank", "strongest", "gain", "sequence_lower", "scored")
                },
                flush=True,
            )
    (args.root / "scores.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )
