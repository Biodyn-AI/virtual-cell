"""Issue and score blind predictions from the direct margins of two new programs."""

import json
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from scripts import growth1087 as neural
from scripts import growth1087_replay as replay
from scripts import growth1115 as original
from scripts import growth1115_shape as shape

COLUMNS = ["line", "a", "b", "x", "y", "batch", "value"]
NETWORK_PIN = "f700df64d7d03625c5cf178520839888e707c935c1db6def130a53f8cc75e7fa"
EXPECTED = {
    "viability": (48, 8, 1200),
    "confluency": (48, 8, 1200),
    "full": (124, 62, 3472),
    "sparse": (1998, 27, 19926),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch for {path.name}")
    return path


def select_values(stream, field, keep):
    # A separate pass omits combination rows at the parser boundary for issuance.
    skipped = np.flatnonzero(~keep) + 1
    selected = pd.read_csv(stream, sep="\t", usecols=[field], skiprows=skipped)
    out = np.full(len(keep), np.nan)
    out[keep] = selected[field].to_numpy(dtype=float)
    if not np.isfinite(out[keep]).all():
        raise ValueError("Nonfinite selected readings")
    return out


def reconstruct(line, a, b, batch, coords, first, second):
    x, y = [np.unique(v) for v in zip(*coords)]
    if min(len(x), len(y)) < 3 or x[0] <= 0 or y[0] <= 0:
        return None
    if not set(x).issubset(first) or not set(y).issubset(second):
        return None
    response = np.full((len(x) + 1, len(y) + 1), np.nan)
    response[0, 0] = 100
    response[1:, 0] = [first[v] for v in x]
    response[0, 1:] = [second[v] for v in y]
    mask = np.zeros((len(x), len(y)), dtype=bool)
    i = {v: k for k, v in enumerate(x)}
    j = {v: k for k, v in enumerate(y)}
    for (u, v), value in coords.items():
        response[i[u] + 1, j[v] + 1] = value
        mask[i[u], j[v]] = True
    key = sha256(json.dumps([a, b, batch]).encode()).hexdigest()
    grid = original.Grid(batch, line, key, np.r_[0, x], np.r_[0, y], response)
    return grid, mask


def ddr_panels(frame):
    # The complete roster is defined by identifiers and coordinate presence,
    # including when all combination responses are deliberately missing.
    groups = defaultdict(lambda: ({}, {}, {}))
    averages = frame.groupby(COLUMNS[:-1], sort=True).value.mean()
    for (line, a, b, x, y, batch), value in averages.items():
        coords, first, second = groups[line, a, b, batch]
        if x > 0 and y > 0:
            coords[x, y] = value
        elif x > 0 and y == 0:
            first[x] = value
        elif y > 0 and x == 0:
            second[y] = value
    panels = {"full": [], "sparse": []}
    for key, (coords, first, second) in groups.items():
        if not coords or min(len(first), len(second)) < 3:
            continue
        entry = reconstruct(*key, coords, first, second)
        if entry is not None:
            panels["full" if entry[1].all() else "sparse"].append(entry)
    return panels


def secondary(frame, endpoint):
    solo = defaultdict(dict)
    paired = defaultdict(dict)
    for line, a, b, x, y, value in frame.itertuples(index=False, name=None):
        if pd.isna(b) and pd.isna(y):
            if x in solo[line, a]:
                raise ValueError("Duplicate standalone dose")
            solo[line, a][x] = value
        else:
            if (x, y) in paired[line, a, b]:
                raise ValueError("Duplicate combination")
            paired[line, a, b][x, y] = value
    panels = []
    for (line, a, b), coords in sorted(paired.items()):
        entry = reconstruct(line, a, b, endpoint, coords, solo[line, a], solo[line, b])
        if entry is None or not entry[1].all():
            raise ValueError("Missing or incomplete secondary design")
        panels.append(entry)
    return panels


def normalize(panel):
    singles = [v for g, _ in panel for v in (g.response[1:, 0], g.response[0, 1:])]
    multiplier = 100 if np.quantile(abs(np.concatenate(singles)), 0.95) < 3 else 1
    low, high = [
        float(np.median([v[k] for v in singles])) * multiplier for k in (0, -1)
    ]
    inhibition = high > low
    if low == high or abs(low - (0 if inhibition else 100)) > 35:
        raise ValueError(
            f"Check margin units before interpreting response ({low}, {high})"
        )
    for g, _ in panel:
        g.response[:] = (
            100 - multiplier * g.response if inhibition else multiplier * g.response
        )
        g.response[0, 0] = 100
    return {
        "multiplier": multiplier,
        "inhibition": inhibition,
        "median_low": low,
        "median_high": high,
    }


def load(root, score=False):
    inventory = verified(
        Path("results/growth1108_inventory.json"), original.growth1111.PIN
    )
    collections = json.loads(inventory.read_text())["collections"]
    panels, checks = {}, {}

    def path(name):
        (entry,) = collections[name]["files"]
        return verified(root / name / entry["name"], entry["local_sha256"])

    with ZipFile(path("targeted")) as archive:
        for endpoint in ("viability", "confluency"):
            filename = f"Data/Secondary screen/NTNU_HTS_secondary_{endpoint}_Biological_Average.tsv"
            with archive.open(filename) as stream:
                frame = pd.read_csv(stream, sep="\t", usecols=range(5))
            frame.columns = ["line", "a", "x", "b", "y"]
            with archive.open(filename) as stream:
                frame["value"] = select_values(
                    stream, "Average", (frame.b.isna() | score).to_numpy()
                )
            panels[endpoint] = secondary(
                frame[["line", "a", "b", "x", "y", "value"]], endpoint
            )

    source = path("ddr")
    frame = pd.read_csv(source, sep="\t", usecols=[0, 1, 2, 3, 4, 6])
    frame.columns = COLUMNS[:-1]
    # Restrict scoring to the same panels whose forecasts were issued.
    roster = ddr_panels(frame.assign(value=np.nan))
    eligible = {g.key for panel in roster.values() for g, _ in panel}
    ids = frame[["line", "a", "b", "batch"]].drop_duplicates()
    keep = [
        (batch, line, sha256(json.dumps([a, b, batch]).encode()).hexdigest())
        in eligible
        for line, a, b, batch in ids.itertuples(index=False, name=None)
    ]
    selected = pd.MultiIndex.from_frame(frame[ids.columns]).isin(
        pd.MultiIndex.from_frame(ids[keep])
    )
    with source.open("rb") as stream:
        frame["value"] = select_values(
            stream,
            "GI",
            selected & ((frame.x.eq(0) | frame.y.eq(0)).to_numpy() | score),
        )
    panels.update(ddr_panels(frame[selected]))
    for endpoint, panel in panels.items():
        grids, lines, count = (
            len(panel),
            len({g.line for g, _ in panel}),
            int(sum(m.sum() for _, m in panel)),
        )
        if (grids, lines, count) != EXPECTED[endpoint]:
            raise ValueError(f"Unexpected {endpoint} panel {(grids, lines, count)}")
        checks[endpoint] = {
            "grids": grids,
            "lines": lines,
            "positions": count,
            "units": normalize(panel),
        }
        for g, mask in panel:
            observed = g.response[1:, 1:][mask]
            if not (np.isfinite(observed).all() if score else np.isnan(observed).all()):
                raise ValueError("Label masking error")
    return panels, checks


def growth(v, r):
    return (v - 100 * r) / np.where(v >= 100 * r, 1 - r, r)


def viability(g, r):
    return 100 * r + g * np.where(g >= 0, 1 - r, r)


def neighborhoods(grid, smooth):
    def triples(v):
        curve = (shape.smooth(v) if smooth else v)[1:]
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(curve, 1, mode="edge"), 3
        )

    a, b = triples(grid.response[:, 0]), triples(grid.response[0])
    return np.column_stack([np.repeat(a, len(b), axis=0), np.tile(b, (len(a), 1))])


def signed_action(x):
    return neural.features(x)[:, 6]


def network_paths(root):
    inventory = verified(Path("results/growth1087_issued.json"), NETWORK_PIN)
    hashes = json.loads(inventory.read_text())["files"]
    nets = {
        k: verified(root / k, h)
        for k, h in hashes.items()
        if k.startswith("models/net")
    }
    if len(nets) != 12:
        raise ValueError("Expected 12 archived networks")
    return nets


def neural_action(x, networks):
    z = neural.features(x)
    direct, ordinal = [], []
    for key, path in networks.items():
        y = replay.layers(z[:, :6], path, 4)
        if key.endswith("_1.npz"):
            ordinal.append(neural.median(y.softmax(1)))
        else:
            direct.append(
                (torch.tensor(z[:, 6], dtype=torch.float32) + 100 * torch.tanh(y[:, 0]))
                .clamp(-100, 200)
                .numpy()
            )
    return np.column_stack(
        [
            np.mean(direct, axis=0, dtype=float),
            np.mean(ordinal, axis=0, dtype=float),
            z[:, 6],
        ]
    )


def transfer(x, networks, normalized):
    native = neural_action(x, networks)
    if normalized:
        latent = np.mean(
            [
                viability(neural_action(growth(x, r), networks), r)
                for r in (0.125, 0.25, 0.5)
            ],
            axis=0,
        )
    else:
        latent = native
    weights = np.array([0.5, 0.25, 0.25])
    return {
        "direct": native[:, 0],
        "ordinal": native[:, 1],
        "signed": native[:, 2],
        "bridged": latent @ weights,
        "unscaled": native @ weights,
        "action": latent[:, 2],
        "neural": latent @ np.array([2 / 3, 1 / 3, 0]),
    }


def projected(values, grids):
    cuts = np.cumsum([g.response[1:, 1:].size for g in grids])[:-1]
    blocks = np.split(values, cuts)
    fixed = [
        shape.project(v.reshape(g.response[1:, 1:].shape)).ravel()
        for g, v in zip(grids, blocks)
    ]
    return (values + np.concatenate(fixed)) / 2


def predict(grids, nets, normalized):
    if not np.isnan(original.labels(grids)).all():
        raise ValueError("Only masked grids are accepted")
    raw, regular = [
        transfer(np.vstack([neighborhoods(g, s) for g in grids]), nets, normalized)
        for s in (False, True)
    ]
    outputs = {
        "ours": projected(regular["bridged"], grids),
        "direct1087": raw["direct"],
        "ordinal1087": raw["ordinal"],
        "signed": raw["signed"],
        "no_smoothing": projected(raw["bridged"], grids),
        "no_projection": regular["bridged"],
        "no_neural": projected(regular["action"], grids),
        "no_independence": projected(regular["neural"], grids),
    }
    # For signed GI, the scale ablation is structurally identical to the model.
    if normalized:
        outputs["no_scale"] = projected(regular["unscaled"], grids)
    return outputs


def by_line(costs, lines):
    return pd.DataFrame(costs).groupby(lines).mean().to_numpy()


def stats(lines, names):
    scores = lines.mean(axis=0)
    others = scores[1:]
    omit = (lines.sum(axis=0) - lines) / (len(lines) - 1)
    rng = np.random.default_rng(1129)
    draws = (
        rng.multinomial(len(lines), np.full(len(lines), 1 / len(lines)), size=10000)
        @ lines
        / len(lines)
    )
    difference = draws[:, 1:].min(axis=1) - draws[:, 0]
    return {
        "mae": dict(zip(names, scores)),
        "best": names[1 + others.argmin()],
        "gain_pct": 100 * (1 - scores[0] / others.min()),
        "ci_points": np.quantile(difference, [0.025, 0.975]).tolist(),
        "omission_wins": int((omit[:, 0] < omit[:, 1:].min(axis=1)).sum()),
        "lines": len(lines),
    }


def calibration_features(x):
    # Exchangeable basis for the deviation from independence. Symmetry avoids
    # encoding a particular choice of the anchor compound or study orientation.
    a, b = x[:, :3], x[:, 3:]
    u, v = [np.clip(1 - curve[:, 1] / 100, 0, 1) for curve in (a, b)]
    weak, strong = np.minimum(u, v), np.maximum(u, v)
    slopes = [np.clip(curve[:, 0] - curve[:, 2], -100, 100) / 100 for curve in (a, b)]
    slopes_a, slopes_b = slopes
    interaction = weak * (1 - strong)
    return 100 * np.column_stack(
        [
            interaction,
            interaction * (strong + weak),
            interaction * (strong - weak),
            weak * strong * (1 - weak),
            weak * strong * (1 - strong),
            slopes_a * slopes_b,
            slopes_a * v + slopes_b * u,
            (slopes_a + slopes_b) * (1 - strong),
            ((a[:, 0] + a[:, 2] - 2 * a[:, 1]) + (b[:, 0] + b[:, 2] - 2 * b[:, 1]))
            / 100,
            (np.minimum(a[:, 1], b[:, 1]) - signed_action(x)) / 100,
        ]
    )


def calibration_fit(grids):
    from scipy.optimize import minimize

    inputs = [neighborhoods(g, True) for g in grids]
    mass = np.concatenate([np.full(len(x), 1 / (len(x) * len(inputs))) for x in inputs])
    x = np.concatenate(inputs)
    features = calibration_features(x)
    residual = original.labels(grids) - signed_action(x)

    def objective(weights):
        error = features @ weights - residual
        cost = np.hypot(error, 2)
        return mass @ cost + 0.15 * (weights @ weights), features.T @ (
            mass * error / cost
        ) + 0.3 * weights

    fit = minimize(objective, np.zeros(features.shape[1]), method="L-BFGS-B", jac=True)
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def calibrated(grids, weights, neural_direct, normalized):
    x = np.concatenate([neighborhoods(g, True) for g in grids])
    prior = signed_action(x)
    corrected = prior + calibration_features(x) @ weights
    hybrid = corrected if normalized else (corrected + neural_direct) / 2
    return {
        "calibrated": projected(hybrid, grids),
        "correction_only": corrected,
        "projected_signed": projected(prior, grids),
    }


def with_mixtures(models):
    from itertools import combinations

    yield from models.items()
    alternatives = [name for name in models if name not in ("ours", "calibrated")]
    for a, b in combinations(alternatives, 2):
        yield f"{a}+{b}", (models[a] + models[b]) / 2


def grid_costs(panel, estimates):
    truth = [g.response[1:, 1:][mask] for g, mask in panel]
    if sum(map(len, truth)) != len(estimates):
        raise ValueError("Forecast length differs from design")
    errors = abs(np.concatenate(truth) - estimates)
    sizes = np.array(list(map(len, truth)))
    return np.add.reduceat(errors, np.r_[0, sizes.cumsum()[:-1]]) / sizes


def older_controls(train, query):
    names, values, _ = original.forecast(train, query, novel=True)
    estimates = dict(zip(names, values.T))
    # Batch inference is numerically equivalent to 1115's per-grid prediction.
    models = shape.fit_models(train)
    raw, base, enriched, prior = [
        np.concatenate(v) for v in zip(*(shape.design(g) for g in query))
    ]
    basic = base + models[0].predict(raw)
    adjusted = (
        prior + (2 * models[1].predict(enriched) + models[2].predict(enriched)) / 3
    )
    np.testing.assert_allclose(basic, estimates["boost_residual"], atol=1e-9, rtol=0)
    estimates["smoothed_product"] = prior
    estimates["shape1115"] = projected((basic + adjusted) / 2, query)
    return estimates


def roster(panel):
    rows = []
    for g, mask in panel:
        h = sha256(json.dumps(g.key).encode())
        for vector in [g.x, g.y, g.response[0], g.response[:, 0], mask]:
            h.update(vector.tobytes())
        rows.append(h.hexdigest())
    return np.array(rows)


def issue(source, networks, folder):
    panels, checks = load(source)
    train, _ = original.load(source)
    nets = network_paths(networks)
    weights = calibration_fit(train)
    grids = [g for panel in panels.values() for g, _ in panel]
    estimates = older_controls(train, grids)
    start = 0
    for name, panel in panels.items():
        local = [g for g, _ in panel]
        mask = np.concatenate([m.ravel() for _, m in panel])
        outputs = predict(local, nets, name in ("viability", "confluency"))
        outputs.update(
            calibrated(
                local,
                weights,
                outputs["direct1087"],
                name in ("viability", "confluency"),
            )
        )
        outputs.update({k: v[start : start + len(mask)] for k, v in estimates.items()})
        start += len(mask)
        path = folder / f"{name}1129.npz"
        forecasts = np.column_stack(list(outputs.values()))[mask]
        if not np.isfinite(forecasts).all():
            raise ValueError("Nonfinite point predictions")
        with path.open("xb") as f:
            np.savez_compressed(
                f,
                roster=roster(panel),
                forecasts=forecasts,
                names=np.array(list(outputs)),
            )
        checks[name].update(sha256=digest(path), methods=list(outputs))
    return {
        "checks": checks,
        "calibration": weights.tolist(),
        "protocol": digest(Path("docs/growth1129_plan.md")),
        "code": digest(Path(__file__)),
    }


def scores(panel, file):
    with np.load(file, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["roster"], roster(panel))
        models = dict(zip(archive["names"].tolist(), archive["forecasts"].T))
    labels, costs = zip(
        *[(name, grid_costs(panel, v)) for name, v in with_mixtures(models)]
    )
    by_group = by_line(np.column_stack(costs), [g.line for g, _ in panel])
    return list(labels), by_group


def compare(labels, lines, model):
    ordered = [model] + [k for k in labels if k != model]
    estimates = stats(lines[:, [labels.index(k) for k in ordered]], ordered)
    estimates["alternatives"] = len(labels) - 1
    estimates["mae"] = {
        k: v
        for k, v in estimates["mae"].items()
        if "+" not in k or k == estimates["best"]
    }
    return estimates


def score(source, folder):
    frozen = json.loads(Path("results/growth1129_issued.json").read_text())
    if frozen["protocol"] != digest(Path("docs/growth1129_plan.md")) or frozen[
        "code"
    ] != digest(Path(__file__)):
        raise ValueError("Post-issuance protocol or code change")
    files = {
        k: verified(folder / f"{k}1129.npz", v["sha256"])
        for k, v in frozen["checks"].items()
    }
    panels, checks = load(source, score=True)
    records, means = {}, {}
    nominees = ("ours", "calibrated")
    for endpoint, panel in panels.items():
        if any(frozen["checks"][endpoint][k] != v for k, v in checks[endpoint].items()):
            raise ValueError("Panel checks changed")
        labels, lines = scores(panel, files[endpoint])
        records[endpoint] = {model: compare(labels, lines, model) for model in nominees}
        means[endpoint] = pd.Series(lines.mean(axis=0), index=labels)
    first, second = means["viability"], means["full"]
    pooled = (first + second).dropna() / 2
    summary = {}
    for model in nominees:
        best = pooled.drop(model).idxmin()
        oracle = (first.drop(model).min() + second.drop(model).min()) / 2
        gain = 100 * (1 - pooled[model] / oracle)
        robust = all(
            records[k][model]["omission_wins"] == records[k][model]["lines"]
            and records[k][model]["gain_pct"] > 0
            for k in ("viability", "full")
        )
        summary[model] = {
            "mae": pooled[model],
            "strongest_shared": best,
            "shared_mae": pooled[best],
            "oracle_mae": oracle,
            "oracle_gain_pct": gain,
            "passed": bool(robust and gain >= 2),
        }
    return {"endpoints": records, "pooled": summary}


if __name__ == "__main__":
    torch.set_num_threads(1)
    action, base, work = sys.argv[1:]
    archive, directory = Path(base), Path(work)
    inputs = archive / "2026-12-22-validation-1106/growth"
    if action == "issue":
        report = issue(inputs, archive / "2026-12-22-growth-1087", directory)
    elif action == "score":
        report = score(inputs, directory)
    else:
        raise ValueError(action)
    print(json.dumps(report, indent=2, allow_nan=False))
