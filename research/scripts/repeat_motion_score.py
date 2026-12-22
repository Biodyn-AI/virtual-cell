"""Seal motion predictions before opening source positions and score the same cells across methods."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_matrix_analog_score import save_immutable
from repeat_motion import NOMINEE, TASKS, reference_families
from repeat_motion_data import SITES, digest

TAIL = 0.05 / (19 * 20)


def collect(root, site, separate=False, expanded=False):
    if separate and expanded:
        raise ValueError("The time-series extension applies to the primary field")
    with np.load(root / f"{site}_inputs.npz") as z:
        take = (
            ~reference_families(z["family"])
            if separate
            else np.ones(len(z["ids"]), bool)
        )
        ids = z["ids"][take]
        issue = z["issue"][take]
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated issue")
        paths = [root / f"{site}_{k}" for k in ("inputs.npz", "inputs.json")]
        if digest(paths[0]) != json.loads(paths[1].read_text())["sha256"]:
            raise ValueError("Input roster changed")
    bank = {}
    tasks = ("numeric", "tabicl") if separate else TASKS
    if expanded:
        tasks = (
            (*tasks, "chronos2", "chronos3")
            if expanded == "both"
            else (*tasks, "chronos2")
        )
    for task in tasks:
        files = root / ("separate_families" if separate else "banks")
        if task in ("chronos2", "chronos3"):
            files = root / "sequence"
        assembled = {}
        for i in sorted(set(issue)):
            f = files / f"{site}_{task}_{i}.npz"
            paths.append(f)
            with np.load(f) as b:
                if (
                    not np.array_equal(b["ids"], ids[issue == i])
                    or int(b["max_input_issue"]) > i
                ):
                    raise ValueError(f"Invalid chronological role: {f.name}")
                names = b["names"].tolist()
                v = b["values"]
                if (
                    len(names) != len(set(names))
                    or v.shape != ((issue == i).sum(), len(names), 2)
                    or not np.isfinite(v).all()
                ):
                    raise ValueError("Incomplete displacement bank")
                for k, vals in zip(names, v.transpose(1, 0, 2)):
                    assembled.setdefault(k, []).append(vals)
        if not set(assembled).isdisjoint(bank):
            raise ValueError("Duplicated motion model")
        for k, parts in assembled.items():
            if len(parts) != len(set(issue)):
                raise ValueError("Missing issue")
            bank[k] = np.concatenate(parts)
    a = bank["aligned/tabicl/median"]
    b = bank["robust_ar"]
    bank[NOMINEE] = (a + b) / 2
    bank["blend/aligned_trees_tabicl"] = (a + bank["aligned/extra"]) / 2
    bank["blend/ou_tabicl"] = (a + bank["ou/observation_noise"]) / 2
    if not separate:
        bank["blend/public"] = (
            a + bank["aligned/tabdpt/median"] + bank["aligned/kumo_large/median"]
        ) / 3
    return ids, list(bank), np.stack(list(bank.values()), 1), paths


def seal(root):
    paths = [
        root / "frozen_plan.md",
        root / "implementation_plan.md",
        root / "time_series_plan.md",
        root / "models.json",
        root / "source_review_observed.json",
    ]
    counts = {}
    for site in SITES:
        for key, separate, expanded in [
            ("primary", False, False),
            ("disjoint", True, False),
            ("with_chronos2", False, True),
            ("with_both_time_models", False, "both"),
        ]:
            ids, names, _, files = collect(root, site, separate, expanded)
            paths += files
            counts[f"{site}/{key}"] = dict(issued=len(ids), methods=len(names))
    receipt = dict(
        nominee=NOMINEE,
        sites=counts,
        sha256={str(p.relative_to(root)): digest(p) for p in paths},
    )
    save_immutable(root / "release.json", receipt)


def verify_release(root):
    if not (root / "release.json").is_file():
        raise ValueError(
            "Both calibrated motion laboratories must be sealed before decoding targets"
        )
    seal(root)


def bootstrap(loss, movies, families, draws):
    rng = np.random.default_rng(2026120719)
    sites = np.unique(movies)
    selected = rng.integers(0, len(sites), (draws, len(sites)))
    out = np.zeros((draws, loss.shape[1]))
    for j, key in enumerate(sites):
        mask = movies == key
        groups, inv, counts = np.unique(
            families[mask], return_inverse=True, return_counts=True
        )
        summed = np.zeros((len(groups), loss.shape[1]))
        np.add.at(summed, inv, loss[mask])
        rows = np.where(selected == j)[0]
        for chunk in range(0, len(rows), 160):
            sel = rows[chunk : chunk + 160]
            w = rng.multinomial(
                len(groups), np.full(len(groups), 1 / len(groups)), len(sel)
            )
            np.add.at(out, sel, (w @ summed) / (w @ counts)[:, None])
    return out / len(sites)


def cluster_draws(loss, movies, clusters, draws):
    """Resample whole acquisition clusters and retain equal weight per selected movie."""
    movie_ids = np.unique(movies)
    mean = np.array([loss[movies == label].mean(0) for label in movie_ids])
    movie_cluster = []
    for label in movie_ids:
        labels = np.unique(clusters[movies == label])
        if len(labels) != 1:
            raise ValueError(
                "A physical movie belongs to multiple acquisition clusters"
            )
        movie_cluster.append(labels[0])
    groups, ix, counts = np.unique(
        movie_cluster, return_inverse=True, return_counts=True
    )
    total = np.zeros((len(groups), loss.shape[1]))
    np.add.at(total, ix, mean)
    rng = np.random.default_rng(2026120719)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), draws)
    return (weights @ total) / (weights @ counts)[:, None]


def assess(names, pred, targets, meta, draws):
    ok = np.isfinite(targets).all(1)
    if ok.sum() == 0:
        return dict(scored=0, issued=len(ok))
    g = {k: v[ok] for k, v in meta.items()}
    y = targets[ok]
    loss = np.linalg.norm(pred[ok] - y[:, None, :], axis=2)
    idx = names.index(NOMINEE)
    rivals = np.arange(len(names)) != idx
    levels = {}
    for key in ("movie", "track", "well", "issue", "family"):
        levels[key] = {str(k): loss[g[key] == k].mean(0) for k in np.unique(g[key])}
    mae = np.mean(list(levels["movie"].values()), 0)
    best = np.flatnonzero(rivals)[np.argmin(mae[rivals])]
    centered = loss - loss[:, idx, None]
    samples = bootstrap(centered, g["movie"], g["family"], draws)
    gain = samples[:, rivals].min(1)
    ci = np.quantile(samples, [0.025, 0.975], axis=0)

    def row(v):
        return dict(mae=float(v[idx]), gain=float(v[rivals].min() - v[idx]))

    cluster_intervals = {}
    for key in ("well", "culture"):
        if key in g and len(np.unique(g[key])) > 1:
            sims = cluster_draws(centered, g["movie"], g[key], draws)[:, rivals].min(1)
            cluster_intervals[key] = dict(
                clusters=len(np.unique(g[key])),
                ci95=np.quantile(sims, [0.025, 0.975]).tolist(),
                lower=float(np.quantile(sims, TAIL)),
            )
    by_movie = list(levels["movie"].values())
    omitted = {
        k: row(np.mean([w for j, w in enumerate(by_movie) if i != j], 0))
        for i, k in enumerate(levels["movie"])
        if len(by_movie) > 1
    }
    return dict(
        issued=len(ok),
        scored=int(ok.sum()),
        attrition_by_issue={
            str(i): dict(
                issued=int((meta["issue"] == i).sum()),
                scored=int((ok & (meta["issue"] == i)).sum()),
            )
            for i in np.unique(meta["issue"])
        },
        whole_cluster_uncertainty=cluster_intervals,
        movies=len(by_movie),
        tracks=len(levels["track"]),
        families=len(levels["family"]),
        mae=float(mae[idx]),
        methods=len(names),
        rank=int((mae < mae[idx] - 1e-10).sum() + 1),
        best=names[best],
        best_mae=float(mae[best]),
        gain=float(mae[best] - mae[idx]),
        ci95=np.quantile(gain, [0.025, 0.975]).tolist(),
        lower=float(np.quantile(gain, TAIL)),
        draws=draws,
        scores={
            k: dict(
                mae=float(mae[j]), gain=float(mae[j] - mae[idx]), ci95=ci[:, j].tolist()
            )
            for j, k in enumerate(names)
        },
        alternate_weightings={
            k: row(np.mean(list(v.values()), 0)) for k, v in levels.items()
        },
        by_movie={k: row(v) for k, v in levels["movie"].items()},
        omit_movie=omitted,
        by_issue={k: row(v) for k, v in levels["issue"].items()},
    )


def score(root, site, separate, draws, expanded=False):
    ids, names, pred, _ = collect(root, site, separate, expanded)
    with (
        np.load(root / f"{site}_inputs.npz") as z,
        np.load(root / f"{site}_truth.npz") as t,
    ):
        take = np.isin(z["ids"], ids)
        if not np.array_equal(ids, z["ids"][take]) or not np.array_equal(
            z["ids"], t["ids"]
        ):
            raise ValueError("Truth order")
        y = t["target"][take] - z["pos"][take, -1]
        meta = {k: z[k][take] for k in ("movie", "track", "well", "family", "issue")}
        if site == "Reading":
            meta["culture"] = np.array([s.split("/", 1)[0] for s in meta["well"]])
    r = assess(names, pred, y, meta, draws)
    if r.get("lower", -1) > 0 and draws < 30000:
        r = assess(names, pred, y, meta, 30000)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("seal", "score"))
    p.add_argument("--draws", type=int, default=6000)
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.root)
    else:
        verify_release(a.root)
        results = {
            s: {
                k: score(a.root, s, sep, a.draws, expanded)
                for k, sep, expanded in [
                    ("primary", False, False),
                    ("disjoint", True, False),
                    ("with_chronos2", False, True),
                    ("with_both_time_models", False, "both"),
                ]
            }
            for s in SITES
        }
        (a.root / "scores.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )
