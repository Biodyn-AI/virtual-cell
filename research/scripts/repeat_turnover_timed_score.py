"""Nominate, seal and evaluate one time-aware procedure at unseen 24-hour endpoints."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_matrix_analog_score import save_immutable
from repeat_matrix_data import file_digest
from repeat_turnover_timed import DEV, TEST, summarize_genes
from repeat_turnover_timed_predict import MAIN, REF
from repeat_turnover_graph_score import aggregate, bootstrap, connected

ALPHA = 0.05 / (16 * 17)


def select_candidate(errors, candidates=MAIN, ref=REF):
    return min(
        candidates, key=lambda k: (max(v[k] / v[ref] for v in errors.values()), k)
    )


def bank(root, site):
    with (
        np.load(root / "forecasts" / f"{site}.npz") as b,
        np.load(root / "features" / f"{site}.npz") as z,
    ):
        ids = z["ids"][~z["role"]]
        if (
            np.isfinite(z["y"][~z["role"]]).any()
            or not np.array_equal(ids, b["ids"])
            or not np.array_equal(z["ids"][z["fit"]], b["anchors"])
        ):
            raise ValueError("Forecast roster or inputs changed")
        names = b["names"].tolist()
        pred = b["values"]
        if (
            len(names) != len(set(names))
            or pred.shape != (len(ids), len(names))
            or not np.isfinite(pred).all()
            or not set(MAIN).issubset(names)
            or REF not in names
        ):
            raise ValueError("Incomplete competitor bank")
        return ids, names, pred


def observations(folder, site, ids):
    with (
        np.load(folder / f"{site}_local.npz") as z,
        np.load(folder / f"{site}_truth.npz") as held,
    ):
        frame = summarize_genes(z, 7 if site in ("bcell", "monocyte") else 6, held)
    if not np.array_equal(ids, frame["gene"][~frame["anchor"]]):
        raise ValueError("Truth and issued genes differ")
    return frame["late_physical"][~frame["anchor"]]


def nominate(root, hist, external):
    errors = {}
    hashes = {}
    for site in DEV:
        ids, names, pred = bank(root, site)
        folder = hist if site in DEV[:2] else external
        obs = observations(folder, site, ids)
        good = np.isfinite(obs).any(1)
        mae = np.mean(abs(pred[good] - np.nanmean(obs[good], 1)[:, None]), 0)
        errors[site] = dict(zip(names, mae.tolist()))
        path = root / "forecasts" / f"{site}.npz"
        hashes[str(path.relative_to(root))] = file_digest(path)
    name = select_candidate(errors)
    save_immutable(
        root / "nomination.json",
        dict(nominee=name, development_mae=errors, sha256=hashes),
    )
    return name


def required_paths(root):
    from repeat_turnover_censoring_score import dependencies

    paths = [
        root / k
        for k in (
            "nomination.json",
            "frozen_plan.md",
            "model_plan.md",
            "complexes.json",
        )
    ]
    paths.extend(
        root / path
        for path in (
            "censoring/frozen_plan.md",
            "source/madrid/manifest.json",
            "source/heidelberg/fraction_manifest.json",
            "source/heidelberg/registered_search_eligibility.json",
            "source/deposit_sha1.json",
        )
    )
    for site in TEST:
        paths.extend(dependencies(root, site))
        paths.append(root / "source" / f"{site}_measurement_manifest.json")
        paths.extend(root / f"{site}_{stage}.json" for stage in ("blind", "local"))
        paths.extend(root / f"{site}_{k}.npz" for k in ("blind", "local"))
        for sub in ("features", "forecasts"):
            paths.append(root / sub / f"{site}.npz")
        folds = ("full", "0", "1", "2", "3")
        paths.extend(root / "graph" / f"{site}_{fold}.npz" for fold in folds)
        for task in ("numeric", "tabicl", "tabdpt"):
            paths.extend(root / "parts" / f"{site}_{task}_{fold}.npz" for fold in folds)
        for task in ("boosted", "kumo_small", "kumo_medium", "kumo_large"):
            paths.append(root / "parts" / f"{site}_{task}_full.npz")
    return paths


def seal(root, hist, external):
    name = nominate(root, hist, external)
    from repeat_turnover_censoring_score import joined

    counts = {}
    for site in TEST:
        ids, names, pred = bank(root, site)
        all_names, _ = joined(root, site, ids, names, pred)
        if name not in names:
            raise ValueError("Missing candidate")
        counts[site] = dict(
            issued=len(ids), methods=len(names), augmented_methods=len(all_names)
        )
    paths = required_paths(root)
    save_immutable(
        root / "release.json",
        dict(
            nominee=name,
            sites=counts,
            sha256={str(p.relative_to(root)): file_digest(p) for p in paths},
        ),
    )


def verify_release(root):
    record = json.loads((root / "release.json").read_text())
    required = {str(p.relative_to(root)) for p in required_paths(root)}
    if not required.issubset(record["sha256"]) or set(record["sites"]) != set(TEST):
        raise ValueError("Inadequate cross-site release")
    for p, h in record["sha256"].items():
        if file_digest(root / p) != h:
            raise ValueError(f"Changed forecast dependency {p}")


def assess(names, pred, obs, genes, annotation, name, draws, alpha=ALPHA):
    idx = names.index(name)
    good = np.isfinite(obs).any(1)
    physical = np.isfinite(obs[good]).any(0)
    if good.sum() < 2 or not physical.any():
        return dict(
            scored=int(good.sum()),
            issued=len(genes),
            reason="Insufficient measured targets",
        )
    obs = obs[good][:, physical]
    pred = pred[good]
    genes = genes[good]
    g = np.arange(len(genes))
    scores = aggregate(pred, obs, g)
    rivals = np.arange(len(names)) != idx
    best = np.flatnonzero(rivals)[np.argmin(scores[rivals])]
    membership = {}
    for cid, group in annotation.items():
        for gene in group:
            membership.setdefault(gene, []).append((len(group), cid))
    blocks = np.array(
        [min(membership[k])[1] if k in membership else "@" + k for k in genes]
    )
    uncertainty = {}
    per_method = None
    for label, cluster in [
        ("gene", genes),
        ("complex", blocks),
        ("connected", connected(genes, annotation)),
    ]:
        r = bootstrap(pred, obs, g, cluster, idx, draws, alpha)
        paired = r.pop("paired")
        if label == "complex":
            per_method = paired
        uncertainty[label] = r
    omits = []
    if obs.shape[1] > 1:
        for i, k in enumerate(np.flatnonzero(physical)):
            v = aggregate(pred, np.delete(obs, i, axis=1), g)
            omits.append(dict(omit_index=int(k), gain=float(v[rivals].min() - v[idx])))
    return dict(
        issued=len(good),
        scored=int(good.sum()),
        physical=int(physical.sum()),
        methods=len(names),
        mae=float(scores[idx]),
        rank=int((scores < scores[idx] - 1e-12).sum() + 1),
        best=names[best],
        best_mae=float(scores[best]),
        gain=float(scores[best] - scores[idx]),
        uncertainty=uncertainty,
        omit_physical=omits,
        scores={
            k: dict(
                mae=float(scores[i]),
                gain=float(scores[i] - scores[idx]),
                ci95=per_method[i],
            )
            for i, k in enumerate(names)
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("hist", type=Path)
    p.add_argument("external", type=Path)
    p.add_argument("stage", choices=["nominate", "seal", "score"])
    p.add_argument("--draws", type=int, default=6000)
    a = p.parse_args()
    if a.stage == "nominate":
        nominate(a.root, a.hist, a.external)
    elif a.stage == "seal":
        seal(a.root, a.hist, a.external)
    else:
        verify_release(a.root)
        nom = json.loads((a.root / "nomination.json").read_text())["nominee"]
        annotations = json.loads((a.root / "complexes.json").read_text())
        result = {}
        for site in TEST:
            ids, names, pred = bank(a.root, site)
            obs = observations(a.root, site, ids)
            r = assess(names, pred, obs, ids, annotations, nom, a.draws)
            if (
                "uncertainty" in r
                and min(x["lower"] for x in r["uncertainty"].values()) > 0
                and a.draws < 30000
            ):
                r = assess(names, pred, obs, ids, annotations, nom, 30000)
            from repeat_turnover_censoring_score import external_report

            r["expanded_field"] = external_report(
                a.root, site, ids, names, pred, obs, annotations, nom, a.draws
            )
            result[site] = r
        (a.root / "scores.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
