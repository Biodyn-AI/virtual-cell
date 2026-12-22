"""Frozen three-site 96-hour matrix transfer using only the two receiving margins."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from scripts import growth1111


@dataclass
class Grid:
    site: str
    line: str
    partner: str
    x: np.ndarray
    y: np.ndarray
    response: np.ndarray

    @property
    def key(self):
        return self.site, self.line, self.partner


def blind(grid):
    response = grid.response.copy()
    response[1:, 1:] = np.nan
    return replace(grid, response=response)


def aggregate(rows):
    wells = defaultdict(list)
    for x, y, value in rows:
        wells[float(x), float(y)].append(float(value))
    x, y = [np.array(sorted(set(axis))) for axis in zip(*wells)]
    repeats = set(map(len, wells.values()))
    if (
        len(repeats) != 1
        or len(wells) != len(x) * len(y)
        or x[0] != 0
        or y[0] != 0
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Incomplete or unbalanced coordinates")
    values = np.array([[np.mean(wells[a, b]) for b in y] for a in x])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite readings")
    return x, y, values, repeats.pop()


def scale(grids):
    origin = np.median([g.response[0, 0] for g in grids])
    singles = np.concatenate([r for g in grids for r in (g.response[1:, 0], g.response[0, 1:])])
    fractional = np.quantile(abs(singles), 0.95) < 3
    if 0.7 <= origin <= 1.3 and fractional:
        return "viability_fraction"
    if 70 <= origin <= 130 and not fractional:
        return "viability_percent"
    if abs(origin) <= 20 and not fractional:
        return "inhibition_percent"
    raise ValueError("Ambiguous origin and single-agent units")


def workbook(path):
    site = path.name.split("_")[0]
    (line,) = [v for v in ("PANC1", "MIAPACA2", "BXPC3") if v in path.name.upper()]
    with ZipFile(path) as book:
        sheet = book.read("xl/worksheets/sheet1.xml")
        if b"<f>" in sheet or b"<f " in sheet:
            raise ValueError("Check formula provenance before prediction")
    book = load_workbook(path, read_only=True, data_only=True)
    records = list(book.active.values)
    book.close()
    design = dict(growth1111.axes(path))
    wells = defaultdict(list)
    if site == "INT-NA":
        for start in (0, 13, 26, 39):
            partner = records[start][1]
            for i, j in product(range(7), repeat=2):
                row = records[start + 4 + i]
                wells[partner].append((row[0], records[start + 3][j + 1], row[j + 1]))
    else:
        for row in records[1:]:
            if row[0] is not None:
                wells[row[1]].append(row[3:6])
    if set(wells) != set(design):
        raise ValueError("Design disagreement")
    for partner, rows in wells.items():
        expected = Counter((float(a), float(b)) for a, b in design[partner])
        if expected != Counter((a, b) for a, b, _ in rows):
            raise ValueError("Coordinate disagreement")
        x, y, values, repeats = aggregate(rows)
        yield Grid(site, line, partner, x, y, values), repeats


def load(root):
    inventory = Path("results/growth1108_inventory.json").read_bytes()
    if sha256(inventory).hexdigest() != growth1111.PIN:
        raise ValueError("Inventory pin mismatch")
    sites = defaultdict(list)
    repeats = defaultdict(Counter)
    for entry in json.loads(inventory)["collections"]["ring"]["files"]:
        if "4drugs" in entry["name"] or "growth calculation" in entry["name"]:
            continue
        path = root / "ring" / entry["name"]
        if sha256(path.read_bytes()).hexdigest() != entry["local_sha256"]:
            raise ValueError("File mismatch")
        for grid, n in workbook(path):
            sites[grid.site].append(grid)
            repeats[grid.site][n] += 1
    roster, checks = [], {}
    for site, grids in sorted(sites.items()):
        units = scale(grids)
        for grid in grids:
            if units == "viability_fraction":
                grid.response *= 100
            elif units == "inhibition_percent":
                grid.response[:] = 100 - grid.response
            roster.append(grid)
        curves = [r for g in grids for r in (g.response[1:, 0], g.response[0, 1:])]
        if np.median([r[-1] for r in curves]) >= np.median([r[0] for r in curves]):
            raise ValueError("Contradictory scale check")
        checks[site] = dict(units=units, repeats=repeats[site], axes_passed=True)
    if len(roster) != 36 or len({g.key for g in roster}) != 36 or len(sites) != 3:
        raise ValueError("Incomplete roster")
    return sorted(roster, key=lambda g: g.key), checks


def outer(a, b):
    return np.outer(a, b).ravel() / 100


def references(grid):
    a, b = grid.response[1:, 0], grid.response[0, 1:]
    curves = [isotonic_regression(v, increasing=False) for v in (a, b)]
    return dict(
        bliss=outer(a, b),
        capped=outer(a.clip(0, 100), b.clip(0, 100)),
        monotone=outer(*curves),
        hsa=np.minimum.outer(a, b).ravel(),
        additive=(np.add.outer(a, b).ravel() - 100).clip(0, 100),
    )


def features(grid):
    # Physical identifiers and laboratory are unavailable to portable fits.
    axes = []
    for doses, curve in [(grid.x, grid.response[:, 0]), (grid.y, grid.response[0])]:
        v = curve[1:]
        prev, following = curve[:-1], np.r_[v[1:], v[-1]]
        axes.append(
            np.column_stack(
                [
                    v,
                    prev,
                    following,
                    v - prev,
                    following - v,
                    np.full_like(v, v.mean()),
                    np.log2(doses[1:] / doses[-1]) * 10,
                ]
            )
        )
    return (
        np.column_stack([np.repeat(axes[0], len(axes[1]), axis=0), np.tile(axes[1], (len(axes[0]), 1))])
        / 25
    )


def transport(source, target):
    if source.key[1:] != target.key[1:] or source.site == target.site:
        raise ValueError("Only transfer a corresponding grid from a different site")
    # Two axes are aligned independently from marginal data. Their tensor
    # product moves the donor interaction surface onto the new experiment.
    aligned, bounds, coordinates = [], [], []
    for x, y, a, b in [
        (source.x, target.x, source.response[:, 0], target.response[:, 0]),
        (source.y, target.y, source.response[0], target.response[0]),
    ]:
        donor, query = np.log2(x[1:]), np.log2(y[1:])
        bounds.append(donor)
        coordinates.append(query.clip(donor.min(), donor.max()))
        z = ((donor[None, :] - query[:, None]) / 2) ** 2 + ((a[None, 1:] - b[1:, None]) / 15) ** 2
        w = np.exp(-0.5 * (z - z.min(axis=1, keepdims=True)))
        aligned.append(w / w.sum(axis=1, keepdims=True))

    def dose(matrix):
        points = tuple(np.meshgrid(*coordinates, indexing="ij"))
        return RegularGridInterpolator(bounds, matrix)(points).ravel()

    def move(matrix):
        return (aligned[0] @ matrix @ aligned[1].T).ravel()

    def odds(values):
        return logit((values / 100).clip(0.02, 0.98))

    observed = source.response[1:, 1:]
    prior = references(source)["bliss"].reshape(observed.shape)
    base = references(target)["bliss"]
    return dict(
        dose=dose(observed),
        dose_residual=base + dose(observed - prior),
        activity=move(observed),
        activity_residual=base + move(observed - prior),
        odds=100 * expit(odds(base) + move(odds(observed) - odds(prior))),
    )


def labels(grids):
    return np.concatenate([g.response[1:, 1:].ravel() for g in grids])


def portable(train, query):
    x, z = [np.vstack([features(g) for g in grids]) for grids in (train, query)]
    prior, base = [np.concatenate([references(g)["bliss"] for g in grids]) for grids in (train, query)]
    estimates = {}
    for tag, fit in [
        ("neighbors", KNeighborsRegressor(n_neighbors=min(16, len(x)), weights="distance")),
        ("ridge", Ridge(alpha=2)),
        ("forest", ExtraTreesRegressor(n_estimators=80, min_samples_leaf=4, random_state=1115, n_jobs=1)),
        (
            "boost",
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=80,
                max_leaf_nodes=12,
                min_samples_leaf=12,
                l2_regularization=1,
                random_state=1115,
            ),
        ),
    ]:
        estimates[tag] = fit.fit(x, labels(train)).predict(z)
        estimates[tag + "_residual"] = fit.fit(x, labels(train) - prior).predict(z) + base
    return estimates


def base_models(train, query, novel):
    if not {g.site for g in train}.isdisjoint(g.site for g in query):
        raise ValueError("Site overlap")
    if novel and not {g.partner for g in train}.isdisjoint(g.partner for g in query):
        raise ValueError("Partner overlap")
    query = [blind(g) for g in query]
    parts = defaultdict(list)
    for g in query:
        for key, v in references(g).items():
            parts[key].append(v)
        if not novel:
            estimates = [transport(d, g) for d in train if d.key[1:] == g.key[1:]]
            for key in estimates[0]:
                parts[key].append(np.mean([m[key] for m in estimates], axis=0))
    merged = {k: np.concatenate(v) for k, v in parts.items()}
    merged.update(portable(train, query))
    return list(merged), np.column_stack(list(merged.values()))


def partition(grids, site, partner):
    train = [g for g in grids if g.site != site and g.partner != partner]
    query = [g for g in grids if g.site == site and (partner is None or g.partner == partner)]
    return train, query


def validation_folds(train, novel):
    partners = sorted({g.partner for g in train}) if novel else [None]
    for site, partner in product(sorted({g.site for g in train}), partners):
        yield partition(train, site, partner)


def mixture(pred, truth, mass):
    # Equal weight per source site and grid. The penalty prevents selection
    # of a single source-specific surface from just two reciprocal folds.
    def objective(w):
        error = pred @ w - truth
        loss = np.hypot(error, 1)
        return mass @ loss + 0.25 * (w @ w), pred.T @ (mass * error / loss) + 0.5 * w

    n = pred.shape[1]
    fit = minimize(
        objective,
        np.ones(n) / n,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options=dict(ftol=1e-10, maxiter=500),
    )
    if not fit.success:
        raise ValueError(fit.message)
    w = fit.x.clip(0, 1)
    return w / w.sum()


def forecast(train, query, novel):
    blocks, truth, mass = [], [], []
    for source, target in validation_folds(train, novel):
        methods, pred = base_models(source, target, novel)
        blocks.append(pred)
        truth.append(labels(target))
        mass.extend(np.full(g.response[1:, 1:].size, 1 / g.response[1:, 1:].size) for g in target)
    cv, y = np.vstack(blocks), np.concatenate(truth)
    weight = np.concatenate(mass) / len(mass)
    names, test = base_models(train, query, novel)
    if names != methods or not np.isfinite(test).all():
        raise ValueError("Nonmatching predictions")
    direct = [names.index(k) for k in ("neighbors", "ridge", "forest", "boost")]
    best_idx = np.argmin(weight @ abs(cv - y[:, None]))
    w = mixture(cv, y, weight)
    ablation = mixture(cv[:, direct], y, weight)
    combined = np.column_stack(
        [test @ w, test[:, direct] @ ablation, test[:, best_idx], test.mean(axis=1), test]
    )
    return (
        ["candidate", "direct_only", "source_best", "mean"] + names,
        combined,
        dict(
            weights=dict(zip(names, w)),
            source_best=names[best_idx],
            direct_only={names[k]: v for k, v in zip(direct, ablation)},
        ),
    )


def shared_mask(grid, roster):
    peers = [g for g in roster if g.key[1:] == grid.key[1:]]
    x, y = [set.intersection(*(set(getattr(g, axis)[1:]) for g in peers)) for axis in ("x", "y")]
    return np.array([a in x and b in y for a, b in product(grid.x[1:], grid.y[1:])])


def issue(grids, out, checks):
    receipt = dict(
        study=1115,
        format_checks=checks,
        source=growth1111.PIN,
        script=sha256(Path(__file__).read_bytes()).hexdigest(),
        tasks={},
    )
    for task, novel in [("known", False), ("novel", True)]:
        forecasts, fits = {}, []
        sites = sorted({g.site for g in grids})
        partners = sorted({g.partner for g in grids}) if novel else [None]
        for site, partner in product(sites, partners):
            train, query = partition(grids, site, partner)
            names, pred, model = forecast(train, [blind(g) for g in query], novel)
            fits.append(
                dict(site=site, partner_fold=partners.index(partner), train_grids=len(train), **model)
            )
            chunks = np.split(pred, np.cumsum([g.response[1:, 1:].size for g in query])[:-1])
            forecasts.update({g.key: p for g, p in zip(query, chunks)})
        if len(forecasts) != len(grids):
            raise ValueError("Unissued predictions")
        path = out / f"predictions1115_{task}.npz"
        with path.open("xb") as f:
            np.savez_compressed(
                f,
                forecasts=np.vstack([forecasts[g.key] for g in grids]),
                roster=np.array([g.key for g in grids]),
            )
        receipt["tasks"][task] = dict(
            methods=names, fits=fits, sha256=sha256(path.read_bytes()).hexdigest()
        )
    return receipt


def with_blends(names, matrix):
    pairs = list(combinations(range(1, len(names)), 2))
    return (
        names + [names[a] + "+" + names[b] for a, b in pairs],
        np.column_stack([matrix] + [(matrix[:, a] + matrix[:, b]) / 2 for a, b in pairs]),
    )


def best(scores, names):
    idx = np.argmin(scores[1:]) + 1
    return dict(
        control=names[idx],
        value=scores[idx],
        candidate=scores[0],
        gap=scores[0] - scores[idx],
        rank=1 + int(sum(scores < scores[0])),
    )


def evaluate(grids, names, matrix):
    names, full = with_blends(names, matrix)
    losses = []
    counts = []
    for grid, pred in zip(grids, np.split(full, np.cumsum([g.response[1:, 1:].size for g in grids])[:-1])):
        err = pred - labels([grid])[:, None]
        shared = shared_mask(grid, grids)
        # Half of the real designs share no exact partner doses. Only the
        # exact-dose summary excludes these grids. Preserve all primary errors.
        exact = abs(err[shared]).mean(0) if shared.any() else np.zeros(err.shape[1])
        losses.append([abs(err).mean(0), (err**2).mean(0), exact])
        counts.append([len(err), shared.sum()])
    losses = np.array(losses)
    counts = np.asarray(counts)
    sites = np.array([g.site for g in grids])

    def average(mask, metric):
        return np.mean(
            [losses[(sites == s) & mask, metric].mean(axis=0) for s in np.unique(sites[mask])], axis=0
        )

    def summary(mask):
        exact = mask & (counts[:, 1] > 0)
        ae, mse, common = average(mask, 0), average(mask, 1), average(exact, 2)
        return dict(
            n=int(mask.sum()),
            exact_designs=int(exact.sum()),
            coordinates=int(counts[mask, 0].sum()),
            shared=int(counts[mask, 1].sum()),
            absolute=best(ae, names),
            rmse=best(np.sqrt(mse), names),
            exact_doses=best(common, names),
            errors=np.array([ae, np.sqrt(mse), common]).T.tolist(),
        )

    overall = summary(np.ones(len(grids), dtype=bool))
    site_reports = {s: summary(sites == s) for s in np.unique(sites)}
    omission = {}
    for key in ("line", "partner"):
        ids = np.array([getattr(g, key) for g in grids])
        omission[key] = [best(average(ids != k, 0), names) for k in sorted(set(ids)) if np.any(ids != k)]
    return dict(
        names=names,
        metrics=["mae", "rmse", "exact_mae"],
        overall=overall,
        sites=site_reports,
        omit=omission,
    )


def score(grids, out, receipt):
    if receipt["script"] != sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Model or scoring code changed")
    reports = {}
    for task, info in receipt["tasks"].items():
        path = out / f"predictions1115_{task}.npz"
        if info["sha256"] != sha256(path.read_bytes()).hexdigest():
            raise ValueError("Prediction hash mismatch")
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["roster"], np.array([g.key for g in grids]))
            reports[task] = evaluate(grids, info["methods"], archive["forecasts"])
    return reports


if __name__ == "__main__":
    action, folder, output = sys.argv[1:]
    roster, checks = load(Path(folder))
    if action == "issue":
        report = issue(roster, Path(output), checks)
    elif action == "score":
        issued = json.loads(Path("results/growth1115_issued.json").read_text())
        report = score(roster, Path(output), issued)
    else:
        raise ValueError("Unknown action")
    print(json.dumps(report, indent=2, allow_nan=False))
