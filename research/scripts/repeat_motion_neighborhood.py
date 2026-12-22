"""Measure whether neighboring cells' past motion predicts the next HeLa displacement."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


def neighbor_vectors(positions, movies, stop, radius):
    """Estimate neighborhood movement and direction at one observed frame in physical units."""
    out = np.zeros((len(positions), 3, 2))
    velocity = positions[:, stop] - positions[:, stop - 1]
    recent = (positions[:, stop] - positions[:, stop - 3]) / 3
    for movie in np.unique(movies):
        ids = np.flatnonzero(movies == movie)
        if len(ids) < 2:
            continue
        xy = positions[ids, stop]
        distances = cdist(xy, xy)
        # Gaussian spatial averaging rules out direction from other fields or experimental runs.
        w = np.exp(-0.5 * (distances / radius) ** 2)
        np.fill_diagonal(w, 0)
        normal = w.sum(1, keepdims=True)
        weights = np.divide(w, normal, where=normal > 1e-8, out=np.zeros_like(w))
        out[ids, 0] = weights @ velocity[ids]
        out[ids, 1] = weights @ recent[ids]
        # Close contacts contribute an outward direction; absolute microscope coordinates cancel.
        dx = xy[:, None, :] - xy[None, :, :]
        direction = dx / np.maximum(distances[:, :, None], 1e-6)
        out[ids, 2] = np.einsum("ij,ijk->ik", w, direction) / np.maximum(normal, 1)
    return out


def design_block(positions, movies, stop):
    last = np.diff(positions[:, stop - 3 : stop + 1], axis=1)
    norm = np.linalg.norm(last, axis=2).sum(1)
    persistence = np.linalg.norm(last.sum(1), axis=1) / np.maximum(norm, 1e-8)
    own = np.concatenate((last, last * persistence[:, None, None]), axis=1)
    return np.concatenate(
        [
            own,
            *(neighbor_vectors(positions, movies, stop, r) for r in (30.0, 80.0, 1e8)),
        ],
        axis=1,
    )


def fit_scalar(train, y, query, penalty=0.08):
    """Fit one scalar per vector, minimizing robust two-dimensional displacement residuals."""
    scale = np.sqrt(np.mean(train**2, axis=(0, 2))).clip(min=1e-6)
    train = train / scale[None, :, None]
    query = query / scale[None, :, None]
    x = train.transpose(0, 2, 1).reshape(-1, len(scale))
    flat = y.reshape(-1)
    weights = np.ones(len(y))
    prior = np.eye(len(scale)) * penalty * len(y)
    for _ in range(8):
        xy = x.T * weights.repeat(2)
        coefs = np.linalg.lstsq(xy @ x + prior, xy @ flat, rcond=None)[0]
        residue = np.linalg.norm((x @ coefs - flat).reshape(-1, 2), axis=1)
        weights = np.minimum(
            1, np.maximum(np.median(residue) * 0.25, 1e-6) / np.maximum(residue, 1e-6)
        )
    return np.einsum("nvd,v->nd", query, coefs)


def issue(inputs):
    design = {}
    target = {}
    methods = {}
    for issue_id in sorted(set(inputs["issue"])):
        mask = inputs["issue"] == issue_id
        xy, movies = inputs["pos"][mask], inputs["movie"][mask]
        for j in (3, 4, 5, 6):
            design[issue_id, j] = design_block(xy, movies, j)
            if j < 6:
                target[issue_id, j] = xy[:, j + 1] - xy[:, j]
        xx = np.concatenate(
            [v for (i, j), v in design.items() if i <= issue_id and j < 6]
        )
        yy = np.concatenate(list(target.values()))
        query = design[issue_id, 6]
        for name, cols in [
            ("own", list(range(6))),
            ("local30", list(range(9))),
            ("local80", list(range(6)) + [9, 10, 11]),
            ("whole_field", list(range(6)) + [12, 13]),
            ("motion_only", list(range(6)) + [6, 7, 9, 10, 12, 13]),
            ("local_and_field", list(range(15))),
        ]:
            methods.setdefault(name, []).append(
                fit_scalar(xx[:, cols], yy, query[:, cols])
            )
        methods.setdefault("nearby_velocity", []).append(query[:, 6])
        methods.setdefault("shared_field_velocity", []).append(query[:, 12])
    return {k: np.concatenate(v) for k, v in methods.items()}


def study(root, out):
    from repeat_matrix_analog_score import save_immutable
    from repeat_motion import NOMINEE
    from repeat_motion_data import SITES
    from repeat_motion_score import assess, bootstrap, collect

    summary = {}
    for site in SITES:
        ids, names, old, _ = collect(root, site, False, "both")
        with np.load(root / f"{site}_inputs.npz") as inputs:
            if not np.array_equal(inputs["ids"], ids):
                raise ValueError("Different receiving roster")
            estimates = issue(inputs)
            last_positions = inputs["pos"][:, -1]
            meta = {
                k: inputs[k]
                for k in ("movie", "track", "well", "issue", "family", "culture")
                if k in inputs
            }
        if site == "Reading":
            meta["culture"] = np.array([w.split("/", 1)[0] for w in meta["well"]])
        baseline = old[:, names.index("aligned/tabdpt/median")]
        # Transport only the incremental neighborhood contribution to both matched existing forecasts.
        for key in (
            "local30",
            "local80",
            "local_and_field",
            "whole_field",
            "motion_only",
        ):
            delta = estimates[key] - estimates["own"]
            estimates["tabdpt_plus_" + key] = baseline + delta
            estimates["frozen_plus_" + key] = old[:, names.index(NOMINEE)] + delta
        all_names = names + list(estimates)
        predictions = np.concatenate(
            (old, np.stack(list(estimates.values()), 1)), axis=1
        )
        out.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            out / f"{site}_forecasts.npz", ids=ids, names=all_names, values=predictions
        )
        with np.load(root / f"{site}_truth.npz") as t:
            if not np.array_equal(t["ids"], ids):
                raise ValueError("Different future roster")
            y = t["target"] - last_positions
        # Existing scoring routines center each paired comparison on the original F19 nominee.
        report = assess(all_names, predictions, y, meta, 6000)
        valid = np.isfinite(y).all(1)
        loss = np.linalg.norm(predictions[valid] - y[valid, None, :], axis=2)
        paired = {}
        for prefix, ref in [
            ("", "own"),
            ("tabdpt_plus_", "aligned/tabdpt/median"),
            ("frozen_plus_", NOMINEE),
        ]:
            keys = [
                prefix + d
                for d in (
                    "local30",
                    "local80",
                    "local_and_field",
                    "whole_field",
                    "motion_only",
                )
            ]
            difference = (
                loss[:, [all_names.index(ref)]]
                - loss[:, [all_names.index(k) for k in keys]]
            )
            intervals = np.quantile(
                bootstrap(
                    difference, meta["movie"][valid], meta["family"][valid], 6000
                ),
                [0.025, 0.975],
                axis=0,
            ).T
            for key, ci in zip(keys, intervals, strict=True):
                paired[key] = {
                    "reference": ref,
                    "gain": report["scores"][ref]["mae"] - report["scores"][key]["mae"],
                    "paired_ci95": ci.tolist(),
                }
        report["neighborhood_ablation"] = paired
        summary[site] = report
    save_immutable(out / "development_scores.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    study(a.original, a.out)
