"""Recompute the complete forecast field, point bias and balanced errors."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import sparse

from scripts import growth1129 as base
from scripts import growth1129_extensions as extra
from scripts import growth1129_predict as predict


def weights(lines, sizes):
    _, index, counts = np.unique(lines, return_inverse=True, return_counts=True)
    total = sum(sizes)
    return sparse.csr_matrix(
        (
            np.repeat(1 / (np.asarray(sizes) * counts[index]), sizes),
            (np.repeat(index, sizes), np.arange(total)),
        )
    )


def audit(panel, path, report, nominal, include=None):
    if include is None:
        include = np.ones(len(panel), dtype=bool)
    lines = [g.line for (g, m), ok in zip(panel, include) if ok]
    truth = [g.response[1:, 1:][m] for g, m in panel]
    lengths = list(map(len, truth))
    select = np.repeat(include, lengths)
    actual = np.concatenate(truth)[select]
    operator = weights(lines, np.array(lengths)[include])
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["roster"], base.roster(panel))
        forecasts = dict(zip(saved["names"].tolist(), saved["forecasts"][select].T))
    independence = np.concatenate(
        [
            np.multiply.outer(g.response[1:, 0], g.response[0, 1:])[m] / 100
            for g, m in panel
        ]
    )[select]
    np.testing.assert_allclose(forecasts["bliss"], independence, atol=1e-10, rtol=0)
    first, mask = panel[np.flatnonzero(include)[0]]
    replay = predict.estimate(first.x, first.y, first.response[:, 0], first.response[0])
    np.testing.assert_allclose(
        forecasts["correction_only"][: mask.sum()],
        replay["correction"][mask],
        atol=1e-10,
        rtol=0,
    )
    # Construct every mean again independently. Use a sparse projection from
    # individual measured outcomes directly to equally weighted line errors.
    field = {k: operator @ abs(v - actual) for k, v in forecasts.items()}
    for a, b in combinations([k for k in forecasts if k not in nominal], 2):
        field[a + "+" + b] = operator @ abs((forecasts[a] + forecasts[b]) / 2 - actual)
    costs = {k: float(v.mean()) for k, v in field.items()}
    bias = {k: float((operator @ (v - actual)).mean()) for k, v in forecasts.items()}
    worst = 0.0
    for model in nominal:
        item = report[model]
        if len(costs) != item["alternatives"] + 1:
            raise ValueError("Method count changed")
        worst = max(worst, max(abs(costs[k] - v) for k, v in item["mae"].items()))
        rival = min(v for k, v in costs.items() if k != model)
        if abs(costs[item["best"]] - rival) > 1e-9:
            raise ValueError("Wrong baseline")
        omissions = np.stack(
            [
                np.delete(np.array(list(field.values())), i, axis=1).mean(axis=1)
                for i in range(len(field[model]))
            ]
        )
        index = list(field).index(model)
        wins = (
            omissions[:, index] < np.delete(omissions, index, axis=1).min(axis=1)
        ).sum()
        if int(wins) != item["omission_wins"]:
            raise ValueError("Omission score changed")
    if worst > 1e-9:
        raise ValueError("Score replay mismatch")
    historical = {
        "bliss",
        "capped",
        "hsa",
        "monotone",
        "additive",
        "shape1115",
        "mean",
        "smoothed_product",
        "boost",
        "boost_residual",
        "forest",
        "forest_residual",
        "neighbors",
        "neighbors_residual",
        "ridge",
        "ridge_residual",
        "direct_only",
        "candidate",
        "source_best",
        "direct1087",
        "ordinal1087",
        "signed",
    }
    old = {k: v for k, v in costs.items() if set(k.split("+")).issubset(historical)}
    best_old = min(old, key=old.get)
    return {
        "max_mae_delta": worst,
        "forecast_rank": 1 + sum(v < costs["ours"] - 1e-10 for v in costs.values()),
        "historical_field": len(old),
        "historical_gain_pct": 100 * (1 - costs["ours"] / old[best_old]),
        "forecasts": len(costs),
        "observations": len(actual),
        "old_best": best_old,
        "old_mae": old[best_old],
        "bias": bias,
        "best_single": min(forecasts, key=costs.get),
        "single_mae": min(costs[k] for k in forecasts),
        "signed_gain_vs_bliss_pct": 100 * (1 - costs["signed"] / costs["bliss"]),
    }


def check(root, folder):
    combined = {}
    for extension in (False, True):
        stem = "growth1129_extensions" if extension else "growth1129"
        reports = json.loads(Path(f"results/{stem}_scores.json").read_text())
        frozen = json.loads(Path(f"results/{stem}_issued.json").read_text())
        if extension:
            panels, keys, _, contexts, _ = extra.load(root, score=True)
            nominees = ["ours"]
        else:
            panels, _ = base.load(root, score=True)
            nominees = ["ours", "calibrated"]
        for name, panel in panels.items():
            lock = frozen["panels" if extension else "checks"][name]
            file = base.verified(folder / f"{name}1129.npz", lock["sha256"])
            if extension:
                combined[name] = audit(
                    panel, file, {"ours": reports["panels"][name]}, nominees
                )
                if name == "primary":
                    warm = {a for line, x, y in contexts[name] for a in (x, y)}
                    keep = np.array(
                        [not warm.intersection((x, y)) for line, x, y in keys[name]]
                    )
                    combined["cold"] = audit(
                        panel, file, {"ours": reports["panels"]["cold"]}, nominees, keep
                    )
            else:
                combined[name] = audit(
                    panel, file, reports["endpoints"][name], nominees
                )
    return combined


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
