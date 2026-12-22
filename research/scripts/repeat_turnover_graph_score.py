"""Release and evaluate one frozen co-complex forecast in two independent acquisitions."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_matrix_analog_score import save_immutable
from repeat_turnover_data import digest
from repeat_turnover_score import align, grouped_error, strongest

DEV = ("dalian", "munich")
TEST = ("swiss", "dundee")


def connected(groups, annotation):
    # Connect through every curated member, including genes unobserved by the assay.
    parent = {}

    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for members in annotation.values():
        if members:
            for other in members[1:]:
                a, b = find(members[0]), find(other)
                if a != b:
                    parent[b] = a
    return np.array([find(str(g)) for g in groups])


def aggregate(pred, obs, groups):
    return np.nanmean(
        grouped_error(pred, obs, groups, np.ones(obs.shape[1], int)), axis=0
    )


def bootstrap(pred, obs, groups, blocks, who, draws, alpha=0.05 / (14 * 15)):
    rng = np.random.default_rng(2026120714)
    unique, index = np.unique(blocks, return_inverse=True)
    by_dish = rng.multinomial(
        obs.shape[1], np.ones(obs.shape[1]) / obs.shape[1], size=draws
    )
    samples = np.full((draws, pred.shape[1]), np.nan)
    for w in np.unique(by_dish, axis=0):
        per_gene = grouped_error(pred, obs, groups, w)
        valid = np.isfinite(per_gene).all(1)
        summed = np.zeros((len(unique), pred.shape[1]))
        np.add.at(summed, index[valid], per_gene[valid])
        denom = np.bincount(index[valid], minlength=len(unique))
        rows = np.flatnonzero((by_dish == w).all(1))
        for start in range(0, len(rows), 160):
            sel = rows[start : start + 160]
            weight = rng.multinomial(
                len(unique), np.full(len(unique), 1 / len(unique)), size=len(sel)
            )
            n = weight @ denom
            good = n > 0
            samples[sel[good]] = (weight[good] @ summed) / n[good, None]
    samples = samples[np.isfinite(samples[:, who])]
    gain = strongest(samples, who)
    return dict(
        ci95=np.quantile(gain, [0.025, 0.975]).tolist(),
        lower=float(np.quantile(gain, alpha)),
        paired=np.quantile(
            samples - samples[:, who, None], [0.025, 0.975], axis=0
        ).T.tolist(),
        draws_used=len(samples),
        blocks=len(unique),
        largest_block_genes=int(np.bincount(index).max()),
    )


def bank_for(root, site):
    frame = np.load(root / "features" / f"{site}.npz")
    ids = frame["ids"][~frame["anchor"]]
    anchors = frame["ids"][frame["anchor"] & np.isfinite(frame["y"])]
    outputs = {}
    for path in ("project", "controls"):
        with np.load(root / path / f"{site}.npz") as b:
            assert np.array_equal(ids, b["ids"]) and np.array_equal(
                anchors, b["anchors"]
            )
            assert b["values"].shape == (len(ids), len(b["names"])) and len(
                set(b["names"])
            ) == len(b["names"])
            assert (
                np.isfinite(b["values"]).all()
                and (b["values"] >= 0).all()
                and (b["values"] <= 1).all()
            )
            outputs.update(
                {path + "/" + k: v for k, v in zip(b["names"], b["values"].T)}
            )
    return ids, frame, outputs


def select(root, historical):
    ratios = {}
    for site in DEV:
        ids, frame, bank = bank_for(root, site)
        y = align(np.load(historical / f"{site}_truth.npz"), ids, "late")
        mask = frame["eligible"][~frame["anchor"]] & np.isfinite(y).any(1)
        _, g = np.unique(frame["group"][~frame["anchor"]][mask], return_inverse=True)
        mae = aggregate(np.column_stack(list(bank.values()))[mask], y[mask], g)
        ratios[site] = dict(zip(bank, map(float, mae)))
    choices = [
        n
        for n in ratios[DEV[0]]
        if n.startswith("project/") and not n.endswith("without_graph_correction")
    ]
    relative = {
        n: max(e[n] / e["controls/X/direct/tabicl_median"] for e in ratios.values())
        for n in choices
    }
    name = min(sorted(relative), key=relative.get)
    save_immutable(
        root / "nomination.json",
        dict(nominee=name, development_mae=ratios, worst_relative_mae=relative),
    )
    return name


def seal(root, historical):
    name = select(root, historical)
    forecast = root / "forecasts"
    forecast.mkdir(exist_ok=True)
    hashes = {
        p: digest(root / p) for p in ("nomination.json", "features/complexes.json")
    }
    for site in TEST:
        ids, frame, bank = bank_for(root, site)
        for label in (
            f"{site}_local.npz",
            f"{site}_blind.npz",
            f"features/{site}.npz",
            f"controls/{site}.npz",
            f"project/{site}.npz",
        ):
            hashes[label] = digest(root / label)
        path = forecast / f"{site}.npz"
        if path.exists():
            with np.load(path) as old:
                assert np.array_equal(old["ids"], ids) and np.array_equal(
                    old["names"], list(bank)
                )
                assert np.array_equal(
                    old["values"], np.column_stack(list(bank.values()))
                )
        else:
            np.savez_compressed(
                path,
                ids=ids,
                names=np.array(list(bank)),
                values=np.column_stack(list(bank.values())),
            )
        hashes[str(path.relative_to(root))] = digest(path)
    save_immutable(root / "release.json", dict(nominee=name, sha256=hashes))


def assess(root, site, endpoint, draws):
    ids, frame, bank = bank_for(root, site)
    held = ~frame["anchor"]
    truth = np.load(root / f"{site}_truth.npz")
    obs = align(truth, ids, "late")
    mask = frame["eligible"][held] if endpoint == "covered" else np.ones(len(ids), bool)
    good = mask & np.isfinite(obs).any(1)
    pred = np.column_stack(list(bank.values()))[good]
    obs = obs[good]
    physical = np.isfinite(obs).any(0)
    obs = obs[:, physical]
    group, first, g = np.unique(
        frame["group"][held][good], return_index=True, return_inverse=True
    )
    assignment = frame["block"][held][good][first]
    components = connected(
        group, json.loads((root / "features/complexes.json").read_text())
    )
    labels = list(bank)
    nominee = json.loads((root / "nomination.json").read_text())["nominee"]
    who = labels.index(nominee)
    mae = aggregate(pred, obs, g)
    best = min((j for j in range(len(labels)) if j != who), key=mae.__getitem__)
    physical_names = truth["physical"]
    lot = []
    for j in range(obs.shape[1]):
        reduced = np.delete(obs, j, 1)
        other = aggregate(pred, reduced, g)
        lot.append(
            dict(
                omit=str(physical_names[j]),
                mae=float(other[who]),
                gain=float(strongest(other, who)),
            )
        )
    early = np.load(root / f"{site}_blind.npz")["early"][held][good][:, physical]
    paired_obs = np.where(np.isfinite(early), obs, np.nan)
    paired = aggregate(pred, paired_obs, g)
    bootstrap_results = {}
    intervals = None
    for desc, blocks in (
        ("gene_dish", group),
        ("complex_dish", assignment),
        ("connected_component_dish", components),
    ):
        summary = bootstrap(pred, obs, g, blocks, who, draws)
        per_method = summary.pop("paired")
        if desc == "complex_dish":
            intervals = per_method
        bootstrap_results[desc] = summary
    return dict(
        nominee=nominee,
        issued=int(mask.sum()),
        scored=int(good.sum()),
        groups=len(group),
        methods=len(labels),
        mae=float(mae[who]),
        rank=int((mae < mae[who] - 1e-12).sum() + 1),
        best=labels[best],
        best_mae=float(mae[best]),
        gain=float(mae[best] - mae[who]),
        uncertainty=bootstrap_results,
        leave_physical_out=lot,
        matched_early_late_dishes=dict(
            scored=int(np.isfinite(paired_obs).any(1).sum()),
            mae=float(paired[who]),
            gain=float(strongest(paired, who)),
        ),
        scores={
            k: dict(
                mae=float(mae[j]),
                gain_to_nominee=float(mae[j] - mae[who]),
                ci95=intervals[j],
            )
            for j, k in enumerate(labels)
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("historical", type=Path)
    p.add_argument("stage", choices=["nominate", "seal", "score"])
    p.add_argument("--draws", type=int, default=6000)
    a = p.parse_args()
    if a.stage == "nominate":
        print(select(a.root, a.historical), flush=True)
    else:
        seal(a.root, a.historical)
        if a.stage == "score":
            reports = {}
            for s in TEST:
                for e in ("covered", "all"):
                    r = assess(a.root, s, e, a.draws)
                    if (
                        e == "covered"
                        and r["uncertainty"]["complex_dish"]["lower"] > 0
                        and a.draws < 30000
                    ):
                        r = assess(a.root, s, e, 30000)
                    reports[s + "/" + e] = r
                    print(s, e, r["rank"], r["mae"], r["gain"], flush=True)
            (a.root / "scores.json").write_text(
                json.dumps(reports, indent=2, allow_nan=False) + "\n"
            )
