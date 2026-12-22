"""Calibrate occupancy and detections to count, with matched direct and flexible regressors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def group_folds(groups):
    groups = np.asarray(groups)
    levels = sorted(set(groups), key=lambda s: hashlib.sha256(str(s).encode()).digest())
    if len(levels) < 2:
        # One-plate calibration can only validate across its individual fields.
        groups = np.arange(len(groups))
        levels = list(groups)
    for subset in np.array_split(levels, min(5, len(levels))):
        test = np.flatnonzero(np.isin(groups, subset))
        train = np.flatnonzero(~np.isin(groups, subset))
        yield train, test


def transformed(rows, keys):
    values = np.asarray([[row[k] for k in keys] for row in rows], dtype=float)
    derived = []
    names = []
    for j, key in enumerate(keys):
        if not key.startswith("area_r"):
            continue
        radius = int(key.split("_")[1][1:])
        fieldarea = []
        for row in rows:
            w, h = row["source_width"], row["source_height"]
            scale = min(1.0, 512 / max(w, h))
            fieldarea.append(round(w * scale) * round(h * scale))
        single = np.pi * radius**2
        occupied = np.clip(values[:, j] * single / np.asarray(fieldarea), 0, 0.995)
        derived.append(-np.log1p(-occupied) * np.asarray(fieldarea) / single)
        names.append("overlap_" + key)
    base = np.column_stack([values, *derived])
    names = keys + names
    if not np.isfinite(base).all() or (base < 0).any():
        raise ValueError("Features must be nonnegative and finite")
    return np.log2(1 + base), names


def lines(x, y, test, shrink=1.0):
    xm = x.mean(0)
    ym = y.mean()
    variance = ((x - xm) ** 2).sum(0)
    slope = np.clip(((x - xm) * (y - ym)[:, None]).sum(0) / (variance + shrink), 0, 3)
    return ym + (test - xm) * slope


def preference(left, right):
    """Use between-reference-group variation to shrink a locally estimated mixture weight."""
    difference = np.asarray(right, float) - np.asarray(left, float)
    center = float(np.mean(difference))
    if np.all(difference == 0):
        return 0.5
    width = max(0.02, float(np.std(difference)) / np.sqrt(len(difference)))
    return float(np.clip(0.5 + center / (2 * width), 0.05, 0.95))


def area_ratio(x, y, query, area):
    shift = np.median(y[:, None] - x[:, area], axis=0)
    cost = np.mean(np.abs(x[:, area] + shift - y[:, None]), axis=0)
    best = int(np.argmin(cost))
    return query[:, area[best]] + shift[best]


def adaptive_area(x, y, query, groups, area, objects, crowded, full_physics, full_tree):
    # Each outer group tests the estimator selected inside the remaining local reference groups.
    errs_ratio = []
    errs_physics = []
    errs_tree = []
    for train, test in group_folds(groups):
        tx, ty = x[train], y[train]
        inner = np.empty_like(tx)
        for a, b in group_folds(np.asarray(groups)[train]):
            inner[b] = lines(tx[a], ty[a], tx[b])
        score = np.mean(np.abs(inner - ty[:, None]), axis=0)
        obj = objects[np.argsort(score[objects], kind="stable")[:3]]
        occ = crowded[np.argsort(score[crowded], kind="stable")[:3]]
        fit = lines(tx, ty, tx)
        testfit = lines(tx, ty, x[test])
        both = np.r_[obj, occ]
        anchor = fit[:, both].mean(1)
        future = testfit[:, both].mean(1)

        def tree(values, design, queries):
            model = ExtraTreesRegressor(
                n_estimators=80,
                min_samples_leaf=1,
                max_features=0.75,
                random_state=47,
                n_jobs=1,
            )
            return model.fit(design, values).predict(queries)

        direct = tree(ty, tx, x[test])
        physics = 0.5 * (direct + future + tree(ty - anchor, tx, x[test]))
        ratio = area_ratio(tx, ty, x[test], area)
        errs_ratio.append(np.mean(np.abs(ratio - y[test])))
        errs_physics.append(np.mean(np.abs(physics - y[test])))
        errs_tree.append(np.mean(np.abs(direct - y[test])))
    ratio = area_ratio(x, y, query, area)
    wp = preference(errs_ratio, errs_physics)
    wt = preference(errs_ratio, errs_tree)
    return {
        "adaptive/ratio": ratio,
        "adaptive/generic": wt * ratio + (1 - wt) * full_tree,
        "coupled/adaptive": wp * ratio + (1 - wp) * full_physics,
    }


def native_mass_models(calibration, count, receiving, groups, fallback):
    """Estimate visible cells from accepted masks and their occupied pixels per local reference cell."""
    fields = calibration + receiving
    keys = sorted(
        k[len("native_count_") :]
        for k in calibration[0]
        if k.startswith("native_count_")
    )
    styles = sorted(k for k in calibration[0] if k.startswith("style_"))
    embeddings = np.array([[r[k] - 1 for k in styles] for r in fields])
    sq = ((embeddings[:, None, :] - embeddings[None, :, :]) ** 2).sum(2)
    observed = np.log2(1 + np.asarray(count, float))
    n = len(calibration)
    area = np.array([r["source_width"] * r["source_height"] for r in fields])
    detected = np.array([[r["native_count_" + k] for k in keys] for r in fields])
    coverage = np.array([[r["native_area_" + k] for k in keys] for r in fields])
    counts = np.log2(1 + detected)
    mass = np.log2(1 + coverage * area[:, None])
    valid = (detected > 0) & (coverage > 0)

    def estimate(train, query):
        dist = sq[np.ix_(query, train)]
        width = np.maximum(1e-8, np.median(dist, axis=1, keepdims=True))
        weights = np.exp(-2 * dist / width)
        weights /= np.maximum(weights.sum(1, keepdims=True), 1e-20)
        direct = weights @ observed[train]
        density_weights = weights[:, :, None] * valid[train][None, :, :]
        density_weights /= np.maximum(density_weights.sum(1, keepdims=True), 1e-20)

        def correct(optical):
            # For mass this is the local mean log fluorescent nuclei per segmented pixel.
            offset = observed[train, None] - optical[train]
            return optical[query] + np.sum(density_weights * offset[None, :, :], axis=1)

        return direct, correct(counts), correct(mass)

    cv_objects = np.empty((n, len(keys)))
    cv_mass = np.empty_like(cv_objects)
    for train, test in group_folds(groups):
        direct, obj, occupied = estimate(train, test)
        cv_objects[test] = np.where(valid[test], obj, direct[:, None])
        cv_mass[test] = np.where(valid[test], occupied, direct[:, None])
    err_objects = np.mean(np.abs(cv_objects - observed[:, None]), axis=0)
    err_mass = np.mean(np.abs(cv_mass - observed[:, None]), axis=0)
    best = np.argsort((err_objects + err_mass) / 2, kind="stable")[:3]
    query = np.arange(n, len(fields))
    direct, obj, occupied = estimate(np.arange(n), query)
    obj = np.where(valid[query], obj, np.asarray(fallback)[:, None])
    occupied = np.where(valid[query], occupied, np.asarray(fallback)[:, None])
    # Both estimates refer to the same nuclei. Inverse squared validation error gives more weight
    # to the observation with smaller between-field disagreement at the enrolled optical scale.
    mix = (err_mass[best] ** 2 + 0.005) / (
        err_mass[best] ** 2 + err_objects[best] ** 2 + 0.01
    )
    component = (mix * obj[:, best] + (1 - mix) * occupied[:, best]).mean(1)
    return {
        "native_mass/direct_style": direct,
        "native_mass/no_occupancy": obj[:, best].mean(1),
        "native_mass/no_count": occupied[:, best].mean(1),
        "coupled/instance_mass": component,
        "coupled/instance_mass_and_image": 0.5 * (component + fallback),
    }


def bank(calibration, count, receiving, groups):
    count = np.asarray(count, float)
    if (
        len(count) != len(calibration)
        or len(groups) != len(count)
        or len(count) < 4
        or np.any(count < 0)
        or not np.isfinite(count).all()
    ):
        raise ValueError("Invalid local calibration")
    keys = sorted(calibration[0])
    n = len(count)
    if any(v.keys() != calibration[0].keys() for v in calibration + receiving):
        raise ValueError("Predictor features must align across fields")
    allx, names = transformed(calibration + receiving, keys)
    x, query = allx[:n], allx[n:]
    y = np.log2(1 + count)
    nrows = len(query)
    banklog = {}
    cv = np.empty_like(x)
    for train, test in group_folds(groups):
        cv[test] = lines(x[train], y[train], x[test])
    pred = lines(x, y, query)
    loss = np.abs(cv - y[:, None]).mean(0)
    objects = np.array(
        [i for i, k in enumerate(names) if k.startswith(("peak_", "native_count_"))]
    )
    area = np.array(
        [i for i, k in enumerate(names) if k.startswith(("area_", "native_area_"))]
    )
    overlap = np.array([i for i, k in enumerate(names) if k.startswith("overlap_")])
    if min(len(area), len(objects), len(overlap)) < 1:
        raise ValueError("Both occupancy and object observations are required")
    choose = lambda indices: indices[np.argsort(loss[indices], kind="stable")]
    oro, aro, cro = map(choose, (objects, area, overlap))
    for tag, idx in [("object", oro), ("area", aro), ("overlap", cro)]:
        banklog["cv/" + tag] = pred[:, idx[0]]
        banklog["cv/" + tag + "_top3"] = pred[:, idx[:3]].mean(1)
    all_measure = choose(np.r_[oro, aro, cro])
    banklog["cv/best_measure"] = pred[:, all_measure[0]]
    banklog["cv/top5_measure"] = pred[:, all_measure[:5]].mean(1)
    for label, idx in [("linear", aro), ("overlap", cro)]:
        for weight in (0.25, 0.5, 0.75):
            # Crowd-adjusted occupancy and direct objects estimate the same number through independent image summaries.
            banklog[f"coupled/{label}_pool{round(100 * weight)}"] = weight * pred[
                :, idx[:3]
            ].mean(1) + (1 - weight) * pred[:, oro[:3]].mean(1)
    for j in np.r_[oro, aro, cro]:
        banklog["calibrated/" + names[j]] = pred[:, j]
        banklog["ratio/" + names[j]] = query[:, j] + np.median(y - x[:, j])
    for j in oro:
        banklog["raw/" + names[j]] = query[:, j]
    for prefix in ("style_", "native_count_"):
        idx = [i for i, k in enumerate(names) if k.startswith(prefix)]
        if idx:
            sx = StandardScaler().fit(x[:, idx])
            banklog["ridge/" + prefix] = (
                Ridge(alpha=10)
                .fit(sx.transform(x[:, idx]), y)
                .predict(sx.transform(query[:, idx]))
            )
    scaler = StandardScaler().fit(x)
    design, q = scaler.transform(x), scaler.transform(query)
    for alpha in (0.1, 1, 10, 100):
        banklog[f"ridge/{alpha}"] = Ridge(alpha=alpha).fit(design, y).predict(q)
    for reg in (0.01, 0.1, 1):
        model = KernelRidge(kernel="rbf", alpha=reg, gamma=1 / design.shape[1]).fit(
            design, y - y.mean()
        )
        banklog[f"rbf_ridge/{reg}"] = y.mean() + model.predict(q)
    for k in (3, 7):
        banklog[f"knn/{k}"] = (
            KNeighborsRegressor(n_neighbors=min(k, n), weights="distance")
            .fit(design, y)
            .predict(q)
        )
    for c in (0.3, 3):
        banklog[f"svr/{c}"] = (
            SVR(C=c, epsilon=0.05, gamma="scale").fit(design, y).predict(q)
        )
    for name, cls in [
        ("extra_trees", ExtraTreesRegressor),
        ("forest", RandomForestRegressor),
    ]:
        for leaf in (1, 3):
            banklog[f"{name}/{leaf}"] = (
                cls(
                    n_estimators=80,
                    min_samples_leaf=leaf,
                    max_features=0.75,
                    random_state=47,
                    n_jobs=1,
                )
                .fit(x, y)
                .predict(query)
            )
    # Estimate missed or merged objects with a local regression around the optical count.
    # Its controlled ablations share precisely the same regressors and calibration records.
    fitted = lines(x, y, x)
    observed_object = fitted[:, oro[:3]].mean(1)
    predicted_object = pred[:, oro[:3]].mean(1)
    observed_occupied = fitted[:, cro[:3]].mean(1)
    predicted_occupied = pred[:, cro[:3]].mean(1)
    for tag, base, test_base in [
        (
            "coupled/overlap",
            0.5 * (observed_object + observed_occupied),
            0.5 * (predicted_object + predicted_occupied),
        ),
        ("ablation/no_object", observed_occupied, predicted_occupied),
        ("ablation/no_area", observed_object, predicted_object),
    ]:
        resid = y - base
        learner = ExtraTreesRegressor(
            n_estimators=80,
            min_samples_leaf=1,
            max_features=0.75,
            random_state=47,
            n_jobs=1,
        )
        tree_resid = learner.fit(x, resid).predict(query)
        ridge_resid = Ridge(alpha=10).fit(design, resid).predict(q)
        banklog[tag + "_residual_extra"] = test_base + tree_resid
        banklog[tag + "_residual_ridge"] = test_base + ridge_resid
        banklog[tag + "_residual_ensemble"] = test_base + 0.5 * (
            tree_resid + ridge_resid
        )
    for tau in (0.1, 0.25, 0.5):
        banklog[f"coupled/partial_physics_{round(100 * tau)}"] = (
            tau * banklog["coupled/overlap_residual_extra"]
            + (1 - tau) * banklog["extra_trees/1"]
        )
    banklog.update(
        adaptive_area(
            x,
            y,
            query,
            groups,
            area,
            objects,
            overlap,
            banklog["coupled/partial_physics_50"],
            banklog["extra_trees/1"],
        )
    )
    banklog["ensemble/ridge_tree"] = 0.5 * (
        banklog["ridge/10"] + banklog["extra_trees/3"]
    )
    banklog["ensemble/measure_ridge_tree"] = (
        banklog["cv/top5_measure"] + banklog["ridge/10"] + banklog["extra_trees/3"]
    ) / 3
    banklog["ensemble/median_generic"] = np.median(
        [
            banklog[k]
            for k in ("ridge/10", "extra_trees/1", "knn/3", "svr/3", "cv/top5_measure")
        ],
        axis=0,
    )
    if any(key.startswith("native_count_") for key in keys):
        banklog.update(
            native_mass_models(
                calibration, count, receiving, groups, banklog["coupled/adaptive"]
            )
        )
    forecasts = {
        name: np.maximum(np.exp2(np.clip(prediction, 0, 30)) - 1, 0)
        for name, prediction in banklog.items()
    }
    forecasts["median"] = np.full(nrows, np.median(count))
    forecasts["mean"] = np.full(nrows, np.mean(count))
    return forecasts


def development(stage, extra=None):
    folder = stage / "history"
    rows = json.loads((folder / "roster.json").read_text())
    features = {}
    for r in rows:
        f = r["field"]
        features[f] = json.loads((folder / (f + ".json")).read_text())
        if extra:
            features[f].update(
                json.loads((extra / "history" / (f + ".json")).read_text())["features"]
            )
    scores = []
    for site in ("Munich", "Sartorius"):
        site_rows = [r for r in rows if r["site"] == site]
        groups = sorted({r["group"] for r in site_rows})
        for trial in range(8):

            def rank(value, split=trial):
                return hashlib.sha256(
                    f"f47/development/{split}/{value}".encode()
                ).digest()

            ordered = sorted(groups, key=rank)
            ncal = max(1, len(groups) // 2)
            if site == "Sartorius":
                ncal = max(ncal, 6)
            cal_groups = set(ordered[:ncal])
            training = [r for r in site_rows if r["group"] in cal_groups]
            # Round-robin across whole receiving reference groups before taking the fixed local budget.
            grouped = [
                sorted(
                    [r for r in training if r["group"] == g],
                    key=lambda r: rank(r["field"]),
                )
                for g in ordered[:ncal]
            ]
            cal = [
                v[i]
                for i in range(max(map(len, grouped)))
                for v in grouped
                if i < len(v)
            ][:24]
            test = [r for r in site_rows if r["group"] not in cal_groups]
            if len(cal) != 24 or not test:
                raise ValueError((site, trial, len(cal), len(test)))
            field = bank(
                [features[r["field"]] for r in cal],
                [r["count"] for r in cal],
                [features[r["field"]] for r in test],
                [r["group"] for r in cal],
            )
            truth = np.log2(1 + np.asarray([r["count"] for r in test]))
            scores.append(
                {
                    "site": site,
                    "trial": trial,
                    "calibration": [r["field"] for r in cal],
                    "held": [r["field"] for r in test],
                    "mae": {
                        k: float(np.mean(np.abs(np.log2(1 + v) - truth)))
                        for k, v in field.items()
                    },
                    "identical": {
                        k: [
                            n
                            for n, z in field.items()
                            if n != k and np.allclose(v, z, rtol=0, atol=1e-10)
                        ]
                        for k, v in field.items()
                        if k.startswith("coupled/")
                    },
                }
            )
    names = scores[0]["mae"]
    ranked = sorted(
        (np.mean([s["mae"][k] for s in scores]), k)
        for k in names
        if k.startswith("coupled/")
    )
    nominee = next(
        (
            k
            for _, k in ranked
            if not set.intersection(*(set(s["identical"][k]) for s in scores))
        ),
        None,
    )
    if nominee is None:
        raise ValueError(
            "All proposed recipes identical to competitors in historical development"
        )
    return {
        "nominee": nominee,
        "historical_panels": scores,
        "candidate_scores": [(k, float(v)) for v, k in ranked],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(development(a.stage, a.extra), indent=2) + "\n")
