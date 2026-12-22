"""Constrained transfer from the issued 1129 support panels to unseen pairs."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from scripts import growth1129 as base


def strips(frame):
    # Sparse combinations have one queried second dose but six measured singles.
    groups = defaultdict(lambda: ({}, {}, {}))
    for (line, a, b, x, y, batch), v in (
        frame.groupby(base.COLUMNS[:-1]).value.mean().items()
    ):
        coords, first, second = groups[line, a, b, batch]
        if x > 0 and y > 0:
            coords[x, y] = v
        elif x > 0:
            first[x] = v
        elif y > 0:
            second[y] = v
    panels, keys = [], []
    for key, (coords, first, second) in groups.items():
        if (len(first), len(second), len(coords)) != (5, 6, 5):
            continue
        if {x for x, y in coords} != set(first) or len({y for x, y in coords}) != 1:
            continue
        y = next(iter(coords))[1]
        if y not in second:
            continue
        grid = base.shape.from_margins(
            np.r_[0, sorted(first)],
            np.r_[0, sorted(second)],
            np.r_[100, [first[x] for x in sorted(first)]],
            np.r_[100, [second[z] for z in sorted(second)]],
        )
        line, a, b, batch = key
        grid.site, grid.line, grid.partner = batch, line, json.dumps([a, b])
        mask = np.zeros((5, 6), dtype=bool)
        mask[:, sorted(second).index(y)] = True
        grid.response[1:, 1:][mask] = [coords[x, y] for x in sorted(first)]
        panels.append((grid, mask))
        keys.append(key)
    return panels, keys


def diagonal(frame, line, excluded):
    singles, pairs = {}, {}
    for name, dose, values in frame.itertuples(index=False, name=None):
        levels = dose.split("|")
        observations = (
            [np.nan] * len(levels)
            if pd.isna(values)
            else list(map(float, values.split("|")))
        )
        if len(observations) != len(levels):
            raise ValueError("Dose and response vectors differ")
        if "-" not in name:
            singles[name] = dict(zip(map(float, levels), observations))
        else:
            a, b = sorted(name.split("-"))
            if (a, b) in excluded:
                continue
            coords = [tuple(map(float, v.split("-"))) for v in levels]
            if any(x != y for x, y in coords):
                raise ValueError("Incomplete diagonal")
            pairs[a, b] = dict(zip(coords, observations))
    panels, keys = [], []
    for (a, b), coords in sorted(pairs.items()):
        entry = base.reconstruct(line, a, b, "primary", coords, singles[a], singles[b])
        if entry is None:
            raise ValueError("Missing singles")
        panels.append(entry)
        keys.append((line, a, b, "primary"))
    return panels, keys


def indicators(keys):
    ids = {}
    rows, cols = [], []
    for i, (line, a, b) in enumerate(keys):
        for category in (
            (),
            ("line", line),
            ("agent", a),
            ("agent", b),
            ("unit", line, a),
            ("unit", line, b),
        ):
            rows.append(i)
            cols.append(ids.setdefault(category, len(ids)))
    return sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(keys), len(ids))
    )


def disjoint(ids, known):
    seen = {tuple(sorted(pair)) for pair in known}
    return [k for k in ids if tuple(sorted(k[1:3])) not in seen]


def load(root, score=False):
    inventory = base.verified(
        Path("results/growth1108_inventory.json"), base.original.growth1111.PIN
    )
    collections = json.loads(inventory.read_text())["collections"]

    def source(name):
        (entry,) = collections[name]["files"]
        return base.verified(root / name / entry["name"], entry["local_sha256"])

    panels, keys = {"primary": []}, {"primary": []}
    mapping = {}
    with ZipFile(source("targeted")) as archive:
        table = (
            "Data/Secondary screen/NTNU_HTS_secondary_viability_Biological_Average.tsv"
        )
        secondary = (
            pd.read_csv(archive.open(table), sep="\t", usecols=[1, 3])
            .dropna()
            .drop_duplicates()
        )
        excluded = set()
        for a, b in secondary.itertuples(index=False, name=None):
            excluded.add(tuple(sorted((a, b))))
            mapping[
                base.sha256(json.dumps([a, b, "viability"]).encode()).hexdigest()
            ] = (a, b)
        files = sorted(
            k
            for k in archive.namelist()
            if k.endswith(".mean_Effect.tsv") and "MACOSX" not in k
        )
        for file in files:
            frame = pd.read_csv(archive.open(file), sep="\t", usecols=[0, 1])
            frame.columns = ["name", "dose"]
            keep = [
                ("-" not in n)
                or (score and tuple(sorted(n.split("-"))) not in excluded)
                for n in frame.name
            ]
            values = pd.read_csv(
                archive.open(file),
                sep="\t",
                usecols=["Response"],
                skiprows=np.flatnonzero(~np.array(keep)) + 1,
            )
            frame["values"] = None
            frame.loc[keep, "values"] = values.Response.to_numpy()
            block, ids = diagonal(frame, Path(file).name.split(".")[0], excluded)
            panels["primary"].extend(block)
            keys["primary"].extend(ids)
    path = source("ddr")
    frame = pd.read_csv(path, sep="\t", usecols=[0, 1, 2, 3, 4, 6])
    frame.columns = base.COLUMNS[:-1]
    for a, b, batch in (
        frame[["a", "b", "batch"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        mapping[base.sha256(json.dumps([a, b, batch]).encode()).hexdigest()] = (a, b)
    _, ids = strips(frame.assign(value=0.0))
    support, _ = base.load(root, score=True)
    ids = disjoint(
        ids,
        [mapping[g.partner] for task in ("full", "sparse") for g, _ in support[task]],
    )
    columns = ["line", "a", "b", "batch"]
    chosen = pd.MultiIndex.from_frame(frame[columns]).isin(
        pd.MultiIndex.from_tuples(ids)
    )
    read = chosen & ((frame.x.eq(0) | frame.y.eq(0)).to_numpy() | score)
    with path.open("rb") as stream:
        frame["value"] = base.select_values(stream, "GI", read)
    panels["strips"], keys["strips"] = strips(frame[chosen])
    reference = {"primary": support["viability"], "strips": support["sparse"]}
    contexts = {}
    checks = {}
    for name, panel in panels.items():
        contexts[name] = [
            (g.line.replace(" ", ""), *mapping[g.partner]) for g, m in reference[name]
        ]
        targets = [(line, a, b) for line, a, b, batch in keys[name]]
        keys[name] = targets
        if {tuple(sorted(k[1:])) for k in contexts[name]}.intersection(
            tuple(sorted(k[1:])) for k in targets
        ):
            raise ValueError("Shared pair")
        groups = len({k[0] for k in targets})
        if (len(panel), groups) != {"primary": (1320, 8), "strips": (4617, 27)}[name]:
            raise ValueError("Unexpected roster")
        checks[name] = {
            "grids": len(panel),
            "lines": groups,
            "pairs": len({k[1:] for k in targets}),
            "units": base.normalize(panel),
        }
        for g, mask in panel:
            readings = g.response[1:, 1:][mask]
            if mask.sum() != 5 or not (
                np.isfinite(readings).all() if score else np.isnan(readings).all()
            ):
                raise ValueError("Unexpected geometry or masking")
    return panels, keys, reference, contexts, checks


def prior(name, baseline):
    a, b = (
        ("bliss", "correction_only")
        if name == "primary"
        else ("signed", "forest_residual")
    )
    return (baseline[a] + baseline[b]) / 2


def adapt(name, keys, panel, reference, contexts, estimates, archive):
    support = "viability" if name == "primary" else "sparse"
    issued = json.loads(Path("results/growth1129_issued.json").read_text())["checks"][
        support
    ]
    path = base.verified(archive / f"{support}1129.npz", issued["sha256"])
    with np.load(path) as old:
        np.testing.assert_array_equal(old["roster"], base.roster(reference))
        old_forecasts = dict(zip(old["names"].tolist(), old["forecasts"].T))
    truth = np.concatenate([g.response[1:, 1:][m] for g, m in reference])
    errors = truth - prior(name, old_forecasts)
    baseline = prior(name, estimates)
    sizes = [int(mask.sum()) for g, mask in reference]
    weight = 1 / np.repeat(sizes, sizes)
    terms = indicators(contexts + keys)
    model = Ridge(alpha=8, fit_intercept=False, solver="lsqr", tol=1e-10)
    fitted = model.fit(
        terms[: len(contexts)],
        np.add.reduceat(errors.clip(-20, 20), np.r_[0, np.cumsum(sizes)[:-1]]) / sizes,
    )
    correction = fitted.predict(terms[len(contexts) :]).repeat(5)
    offsets = (
        pd.Series(errors).groupby(np.repeat([k[0] for k in contexts], sizes)).mean()
    )
    estimates["ours"] = baseline + correction / 2
    estimates["unshrunk"] = baseline + correction
    estimates["global_offset"] = baseline + errors.mean()
    estimates["line_offset"] = baseline + np.repeat([offsets[k[0]] for k in keys], 5)

    def inputs(grids):
        return np.vstack([base.neighborhoods(g, False)[m.ravel()] for g, m in grids])

    boost = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=80,
        max_leaf_nodes=12,
        min_samples_leaf=12,
        l2_regularization=1,
        random_state=1129,
        early_stopping=False,
    )
    estimates["support_boost"] = boost.fit(
        inputs(reference), truth, sample_weight=weight / weight.mean()
    ).predict(inputs(panel))
    estimates["support_residual"] = baseline + boost.fit(
        inputs(reference), errors, sample_weight=weight / weight.mean()
    ).predict(inputs(panel))


def issue(root, folder):
    panels, keys, reference, contexts, checks = load(root)
    train, _ = base.original.load(root)
    weights = base.calibration_fit(train)
    grids = [g for panel in panels.values() for g, m in panel]
    if not np.isnan(base.original.labels(grids)).all():
        raise ValueError("Unmasked outcomes")
    outputs = base.older_controls(train, grids)
    raw = np.vstack([base.neighborhoods(g, False) for g in grids])
    smoothed = np.vstack([base.neighborhoods(g, True) for g in grids])
    outputs["signed"] = base.signed_action(raw)
    outputs["correction_only"] = (
        base.signed_action(smoothed) + base.calibration_features(smoothed) @ weights
    )
    start = 0
    for name, panel in panels.items():
        mask = np.concatenate([m.ravel() for _, m in panel])
        estimates = {k: v[start : start + len(mask)][mask] for k, v in outputs.items()}
        start += len(mask)
        adapt(
            name, keys[name], panel, reference[name], contexts[name], estimates, folder
        )
        path = folder / f"{name}1129.npz"
        saved = np.column_stack(list(estimates.values()))
        if not np.isfinite(saved).all():
            raise ValueError("Nonfinite estimate")
        with path.open("xb") as f:
            np.savez_compressed(
                f,
                roster=base.roster(panel),
                forecasts=saved,
                names=np.array(list(estimates)),
            )
        checks[name]["sha256"] = base.digest(path)
        checks[name]["methods"] = list(estimates)
    return {
        "panels": checks,
        "code": base.digest(Path(__file__)),
        "protocol": base.digest(Path("docs/growth1129_diagonal_plan.md")),
    }


def score(root, folder):
    frozen = json.loads(Path("results/growth1129_extensions_issued.json").read_text())
    if frozen["code"] != base.digest(Path(__file__)) or frozen[
        "protocol"
    ] != base.digest(Path("docs/growth1129_diagonal_plan.md")):
        raise ValueError("Code or protocol changed")
    files = {
        k: base.verified(folder / f"{k}1129.npz", v["sha256"])
        for k, v in frozen["panels"].items()
    }
    panels, keys, _reference, contexts, _checks = load(root, True)
    reports = {}
    for name, panel in panels.items():
        with np.load(files[name]) as saved:
            np.testing.assert_array_equal(saved["roster"], base.roster(panel))
            forecasts = dict(zip(saved["names"].tolist(), saved["forecasts"].T))
        formulas = prior(name, forecasts)
        warm = {a for _, a, b in contexts[name]} | {b for _, a, b in contexts[name]}
        for label in [name, "cold"] if name == "primary" else [name]:
            include = np.array(
                [
                    label != "cold" or (a not in warm and b not in warm)
                    for _, a, b in keys[name]
                ]
            )
            groups = np.array([g.line for g, m in panel])[include]
            if label == "cold" and len(groups) != 528:
                raise ValueError("Wrong number of fully cold pairs")
            methods, values = zip(
                *[
                    (k, base.grid_costs(panel, v)[include])
                    for k, v in base.with_mixtures(forecasts)
                ]
            )
            lines = base.by_line(np.column_stack(values), groups.tolist())
            stats = base.compare(list(methods), lines, "ours")
            stats["formula_mae"] = float(
                base.by_line(
                    base.grid_costs(panel, formulas)[include, None], groups.tolist()
                ).mean()
            )
            reports[label] = stats
    main = [reports[k] for k in ("primary", "strips")]
    gain = 100 * (
        1 - sum(k["mae"]["ours"] for k in main) / sum(k["mae"][k["best"]] for k in main)
    )
    return {
        "panels": reports,
        "oracle_gain_pct": gain,
        "passed": bool(gain >= 2)
        and all(k["omission_wins"] == k["lines"] and k["gain_pct"] > 0 for k in main),
    }


if __name__ == "__main__":
    action, archive, work = sys.argv[1:]
    report = {"issue": issue, "score": score}[action](Path(archive), Path(work))
    print(json.dumps(report, indent=2, allow_nan=False))
