"""Exploratory monotonicity correction for released 96h viability surfaces."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.isotonic import isotonic_regression

from scripts import growth1115 as original


def smooth(curve):
    curvature = np.diff(np.eye(len(curve)), n=2, axis=0)
    penalized = np.linalg.solve(np.eye(len(curve)) + 0.1 * curvature.T @ curvature, curve)
    return (curve + isotonic_regression(penalized, increasing=False)) / 2


def project(matrix):
    # Dykstra's algorithm keeps both projection residuals. Ordinary alternating
    # row and column smoothing need not yield the nearest feasible matrix.
    current = matrix.copy()
    residual = [np.zeros_like(current), np.zeros_like(current)]
    for _ in range(1000):
        change = 0.0
        for axis in (0, 1):
            before = current
            trial = current + residual[axis]
            current = np.apply_along_axis(isotonic_regression, axis, trial, increasing=False)
            residual[axis] = trial - current
            change = max(change, np.max(abs(current - before)))
        if change < 1e-9 and np.diff(current, axis=0).max() < 1e-8:
            return current
    raise ArithmeticError("Projection failed to converge")


def from_margins(x, y, a, b):
    x, y, a, b = (np.asarray(v, dtype=float) for v in (x, y, a, b))
    for doses, values in ((x, a), (y, b)):
        if (
            doses.ndim != 1
            or doses.shape != values.shape
            or len(doses) < 3
            or doses[0] != 0
            or not np.isfinite(doses).all()
            or not (np.diff(doses) > 0).all()
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Both dose axes must start at zero and increase, with one finite value per dose"
            )
    if a[0] != b[0]:
        raise ValueError("Supply the same zero-dose reading on both axes")
    body = np.full((len(x), len(y)), np.nan)
    body[:, 0], body[0, :] = a, b
    return original.Grid("query", "unnamed", "unnamed", x, y, body)


def design(g):
    a, b = smooth(g.response[:, 0]), smooth(g.response[0])
    # The axes share one vehicle, so reconcile the two smoothed origin estimates.
    a[0] = b[0] = (a[0] + b[0]) / 2
    regular = from_margins(g.x, g.y, a, b)
    raw = original.features(g)
    base = original.references(g)["bliss"]
    prior = original.references(regular)
    enriched = np.column_stack((raw, original.features(regular), base, prior["bliss"], prior["hsa"]))
    return raw, base, enriched, prior["bliss"]


def fit_models(train):
    raw, base, enriched, prior = [np.concatenate(v) for v in zip(*(design(g) for g in train))]
    truth = original.labels(train)

    def boost():
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=80,
            max_leaf_nodes=12,
            min_samples_leaf=12,
            l2_regularization=1,
            random_state=1115,
        )

    forest = ExtraTreesRegressor(n_estimators=80, min_samples_leaf=4, random_state=1115, n_jobs=1)
    return (
        boost().fit(raw, truth - base),
        boost().fit(enriched, truth - prior),
        forest.fit(enriched, truth - prior),
    )


def predict(models, g):
    raw, base, enriched, prior = design(original.blind(g))
    basic = base + models[0].predict(raw)
    adjusted = prior + (2 * models[1].predict(enriched) + models[2].predict(enriched)) / 3
    combined = (basic + adjusted) / 2

    def soft(v):
        return (v + project(v.reshape(g.response[1:, 1:].shape)).ravel()) / 2

    return dict(
        shape=soft(combined),
        unprojected=combined,
        adjusted=soft(adjusted),
        projected_boost=soft(basic),
        smoothed_only=prior,
        basic=basic,
    )


def compare(grids, folder, task):
    info = json.loads(Path("results/growth1115_issued.json").read_text())["tasks"][task]
    path = folder / f"predictions1115_{task}.npz"
    if sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Base estimates changed")
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["roster"], np.array([g.key for g in grids]))
        base = archive["forecasts"]
    names = info["methods"]
    partners = sorted({g.partner for g in grids}) if task == "novel" else [None]
    predictions = {}
    for site, partner in product(sorted({g.site for g in grids}), partners):
        train, query = original.partition(grids, site, partner)
        models = fit_models(train)
        predictions.update({g.key: predict(models, g) for g in query})
    p = {
        name: np.concatenate([predictions[g.key][name] for g in grids])
        for name in predictions[grids[0].key]
    }
    np.testing.assert_allclose(p["basic"], base[:, names.index("boost_residual")], atol=1e-9, rtol=0)
    previous = (p["basic"] + base[:, names.index("mean")]) / 2
    chunk = np.split(previous, np.cumsum([g.response[1:, 1:].size for g in grids])[:-1])
    p["projected_blend"] = (
        previous
        + np.concatenate(
            [project(v.reshape(g.response[1:, 1:].shape)).ravel() for g, v in zip(grids, chunk)]
        )
    ) / 2
    out = folder / f"shape1115_{task}.npz"
    with out.open("xb") as f:
        np.savez_compressed(f, **p)
    field = original.evaluate(grids, ["shape"] + names[1:], np.column_stack([p["shape"], base[:, 1:]]))
    settings = original.evaluate(grids, list(p), np.column_stack(list(p.values())))
    ablations = {
        label: dict(zip(p, scores["errors"]))
        for label, scores in dict(overall=settings["overall"], **settings["sites"]).items()
    }
    for row in [field["overall"], *field["sites"].values()]:
        del row["errors"]
    return dict(
        sha256=sha256(out.read_bytes()).hexdigest(),
        ablations=ablations,
        overall=field["overall"],
        sites=field["sites"],
        omit=field["omit"],
        metrics=field["metrics"],
    )


if __name__ == "__main__":
    action, source, target = sys.argv[1:]
    if action == "predict":
        weights = joblib.load(source)
        query = from_margins(**json.loads(Path(target).read_text()))
        print(json.dumps(predict(weights, query)["shape"].reshape(query.response[1:, 1:].shape).tolist()))
    else:
        roster, _ = original.load(Path(source))
        if action == "compare":
            print(json.dumps({t: compare(roster, Path(target), t) for t in ("known", "novel")}, indent=2))
        elif action == "export":
            path = Path(target) / "viability1115.joblib"
            with path.open("xb") as dest:
                joblib.dump(fit_models(roster), dest, compress=3)
            print(
                json.dumps(
                    dict(
                        file=path.name,
                        sha256=sha256(path.read_bytes()).hexdigest(),
                        bytes=path.stat().st_size,
                        grids=len(roster),
                        coordinates=len(original.labels(roster)),
                    ),
                    indent=2,
                )
            )
        else:
            raise ValueError(action)
