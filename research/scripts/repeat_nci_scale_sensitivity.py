"""Fit the F92 supplementary normalization using only its signed training context."""

import numpy as np

from scripts.repeat_nci_binary_net_loss import physical_risk_features
from scripts.repeat_nci_logistic_replay import physical_logistic


def risk_features(matrix, columns, fraction):
    columns = list(columns)
    names = [name[3:] for name in columns if name.startswith("d0/")]
    indices = [columns.index(f"d{dose}/{name}") for dose in range(3) for name in names]
    doses = matrix[:, indices].reshape(len(matrix), 3, len(names))
    return physical_risk_features(doses, names, scale_fraction=fraction)


def training_folds(sites, dates):
    for start, stop in ((.5, .75), (.75, 1.)):
        earlier = np.zeros(len(dates), dtype=bool)
        held = np.zeros_like(earlier)
        for site in np.unique(sites):
            mask = sites == site
            unique_dates = np.unique(dates[mask])
            first, last = int(len(unique_dates) * start), int(len(unique_dates) * stop)
            earlier |= mask & np.isin(dates, unique_dates[:first])
            held |= mask & np.isin(dates, unique_dates[first:last])
        yield earlier, held


def issue_scale_forecast(x, y, queries, columns, sites, dates, cells):
    losses = {}
    for fraction in (0., .25, .5, .75, 1.):
        predictors = risk_features(x, columns, fraction)
        predictions = np.full(len(y), np.nan)
        for earlier, held in training_folds(sites, dates):
            predictions[held] = physical_logistic(predictors[earlier], y[earlier], predictors[held])["probabilities"]
        tested = np.isfinite(predictions)
        squared = (predictions - y) ** 2
        by_site = {}
        for site in np.unique(sites):
            selected = tested & (sites == site)
            by_site[str(site)] = float(np.mean([squared[selected & (cells == c)].mean() for c in np.unique(cells[selected])]))
        losses[fraction] = {"sites": by_site, "mean": np.mean(list(by_site.values()))}
    minimum_loss = min(item["mean"] for item in losses.values())
    fraction = min(f for f, item in losses.items() if item["mean"] <= minimum_loss + 1e-12)
    forecast = physical_logistic(risk_features(x, columns, fraction), y, risk_features(queries, columns, fraction))
    return forecast["probabilities"], fraction, losses
