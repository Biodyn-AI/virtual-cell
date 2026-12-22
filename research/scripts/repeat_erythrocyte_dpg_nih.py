"""Issue the frozen equal-input comparison on new NIH/FDA red-cell storage units."""

import json
import re
from itertools import product
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from repeat_erythrocyte_dpg import CLOCK, empirical
from repeat_erythrocyte_dpg_issue import digest
from repeat_erythrocyte_dpg_readout import (
    DAYS,
    FRACTIONS,
    curves,
    blend,
    early_rate_ratio,
    historical_panels,
    native_forecasts,
    population_rate,
)
from repeat_erythrocyte_dpg_review import cells
from scipy.special import softmax
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SOURCE_SHA = "18b2cddceb51ae56750932d1716007de6644767619247f14aec29e7634360689"
SHEET = "Absolute Quant"


def collection_day(acquisition, time):
    number = int(time.split(" ")[1])
    match = re.search(r"_Day(\d+)_H_RBC", acquisition, re.I)
    day = 0 if number == 1 else number
    if not match or int(match[1]) != day:
        raise ValueError(
            f"Inconsistent time and human acquisition: {acquisition}, {time}"
        )
    return day


def roster(book):
    assert digest(book) == SOURCE_SHA
    workbook = load_workbook(book, read_only=True, data_only=True)
    sheet = workbook[SHEET]
    headers = list(sheet.iter_rows(min_row=1, max_row=3, values_only=True))
    assert "Absolute quantities (uM)" in headers[0][0]
    assert headers[1][35] == "2-3-Bisphosphoglycerate" and headers[2][35] == "C03339"
    physical = {}
    for i, (name, unit, species, time) in enumerate(
        sheet.iter_rows(min_row=4, max_col=4, values_only=True), 4
    ):
        if species == "HS" and time in ("Day 01", "Day 07", "Day 14"):
            day = collection_day(name, time)
            bag = physical.setdefault(unit, {})
            assert day not in bag
            bag[day] = "AJ" + str(i)
    workbook.close()
    assert set(physical) == {f"HS {i:02d}" for i in range(1, 22)}
    assert all(set(b) == {0, 7, 14} for b in physical.values())
    return physical


def published(frozen, examples):
    trace = json.loads((frozen / "traces/t1_ph1_g1.json").read_text())
    original = {float(k): v for k, v in trace["amount"].items()}
    fields = {}
    forecasts = []
    for a, b, c, r in examples:
        speeds = [v for v in CLOCK if all(v * t in original for t in (a, b, c))]
        expected = np.array([original[v * b] / original[v * a] for v in speeds])
        future = np.array([original[v * c] / original[v * b] for v in speeds])
        mass = softmax(
            -0.5 * (np.log(r / expected) / 0.25) ** 2 - 0.5 * np.log2(speeds) ** 2
        )
        forecasts.append(mass @ future)
        for v, forecast in zip(speeds, future, strict=True):
            fields.setdefault(f"published/clock_{v}", []).append(forecast)
    fields["published/clock_updated"] = forecasts
    fields["published/native"] = fields["published/clock_1"]
    return fields


def regression_fields(panels, prefix):
    def features(rows):
        a, b, c, r = np.asarray(rows)[:, :4].T
        return np.column_stack((b - a, c - b, np.log(r) / (b - a)))

    train = np.vstack(list(panels.values()))
    weights = np.concatenate([np.full(len(r), 1 / len(r)) for r in panels.values()])
    # Normalize total weight to the row count so regularization has its usual scale.
    weights *= len(train) / weights.sum()
    x = features(train)
    scale = StandardScaler().fit(x, sample_weight=weights)
    x, query = scale.transform(x), scale.transform(features(prefix))
    outcome_rate = np.log(train[:, 4]) / (train[:, 2] - train[:, 1])
    horizon = prefix[:, 2] - prefix[:, 1]
    methods = {f"ridge/{a}": Ridge(alpha=a) for a in (0.1, 1, 10)}
    for depth, leaf in product((1, 2, None), (1, 3)):
        methods[f"forest/{depth}/{leaf}"] = RandomForestRegressor(
            n_estimators=100,
            max_depth=depth,
            min_samples_leaf=leaf,
            n_jobs=1,
            random_state=6614,
        )
    return {
        f"balanced/{name}": np.exp(
            model.fit(x, outcome_rate, sample_weight=weights).predict(query) * horizon
        )
        for name, model in methods.items()
    }


def issue(book, historical, calibration, folder):
    if (folder / "joint_seal.json").exists():
        raise FileExistsError("This cohort already has sealed forecasts")
    index = roster(book)
    allowed = {d for unit in index.values() for day, d in unit.items() if day in (0, 7)}
    readings = cells(book, SHEET, allowed)
    assert set(readings) == allowed and all(
        isinstance(v, (float, int)) and v > 0 for v in readings.values()
    )
    ids = sorted(index)
    prefix = np.array(
        [[0, 7, 14, readings[index[i][7]] / readings[index[i][0]]] for i in ids]
    )
    panels = historical_panels(historical)
    prior = population_rate(panels)
    fit = json.loads((calibration / "historical_readout.json").read_text())
    frac, weight = fit["full_selection_native"]["setting"]
    assert (frac, weight) == (1, 0.5) and fit["full_selection_early_rate"][
        "setting"
    ] == [1, 0.5]
    physical = curves(calibration)
    raw = native_forecasts(physical, prefix)
    horizon = prefix[:, 2] - prefix[:, 1]
    forecasts = {"project": blend(raw[frac], horizon, prior, weight)}
    for f, w in product(FRACTIONS, FRACTIONS):
        if (f, w) != (frac, weight):
            forecasts[f"readout/{f}/weight/{w}"] = blend(raw[f], horizon, prior, w)
    for w in FRACTIONS:
        forecasts[f"early_rate/{w}"] = blend(
            early_rate_ratio(prefix), horizon, prior, w
        )
    forecasts["ablation/no_donor_turnover"] = blend(
        np.full(
            len(ids),
            physical[frac][2, DAYS.index(14)] / physical[frac][2, DAYS.index(7)],
        ),
        horizon,
        prior,
        weight,
    )
    forecasts["ablation/prior_only"] = np.exp(horizon * prior)
    forecasts["previous/unshrunk"] = raw[1]
    for k, p in panels.items():
        forecasts[f"prior/{k}"] = np.exp(horizon * population_rate({k: p}))
    forecasts.update(published(historical, prefix))
    for label, history in (
        ("opened", np.vstack(list(panels.values()))),
        ("singapore", panels["Singapore"]),
    ):
        forecasts.update(
            {f"{label}/{k}": v for k, v in empirical(prefix, history).items()}
        )
    forecasts.update(regression_fields(panels, prefix))
    alternate = prefix.copy()
    alternate[:, 0] = 1
    forecasts["clock_sensitivity/project"] = blend(
        native_forecasts(physical, alternate)[frac], horizon, prior, weight
    )
    forecasts["clock_sensitivity/early_rate"] = blend(
        early_rate_ratio(alternate), horizon, prior, 0.5
    )
    matrix = np.asarray(list(forecasts.values()))
    assert np.isfinite(matrix).all() and (matrix >= 0).all()
    np.savez_compressed(
        folder / "forecasts.npz",
        ids=np.array(ids),
        names=np.array(list(forecasts)),
        values=matrix,
    )
    (folder / "prefixes.json").write_text(
        json.dumps(dict(zip(ids, prefix.tolist())), indent=2) + "\n"
    )
    (folder / "sample_addresses.json").write_text(json.dumps(index, indent=2) + "\n")
    dependencies = [
        book,
        folder / "PROTOCOL.md",
        folder / "forecasts.npz",
        folder / "prefixes.json",
        folder / "sample_addresses.json",
        historical / "scores.json",
        historical / "prefixes.json",
        historical / "historical_selection.json",
        historical / "traces/t1_ph1_g1.json",
        calibration / "historical_readout.json",
        calibration / "PROTOCOL.md",
        *calibration.glob("readout_*.json"),
        *sorted((folder / "repro").glob("*.py")),
    ]
    seal = {
        "n_units": len(ids),
        "n_methods": len(forecasts),
        "primary_setting": [frac, weight],
        "prior_daily_log_rate": prior,
        "files": {str(p.relative_to(folder.parent)): digest(p) for p in dependencies},
    }
    (folder / "joint_seal.json").write_text(json.dumps(seal, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    issue(*map(Path, sys.argv[1:]))
