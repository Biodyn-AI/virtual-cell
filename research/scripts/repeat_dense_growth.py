"""Five-clock nuclear count forecasts with empirically calibrated carrying capacity."""

import json
import numpy as np
import pandas as pd

from repeat_growth_early_slowdown import bank as transient_bank

GROUP = ["site", "plate", "line", "drug", "dose", "state"]
CLOCKS = ["count0", "count12", "count24", "count36", "count48"]
CAPACITIES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, np.inf)


def grouped_counts(raw):
    if any("72" in name for name in raw):
        raise ValueError("72-hour values cannot enter the forecaster")
    a = raw.copy()
    if "state" not in a:
        a["state"] = ""
    a["state"] = a.state.fillna("")
    if (
        a[GROUP + ["well", "acquisition"]].isna().any().any()
        or a.duplicated(GROUP + ["acquisition", "well"]).any()
    ):
        raise ValueError("Ambiguous physical acquisition and well keys")
    a = a[np.isfinite(a[CLOCKS]).all(axis=1)].copy()
    if a.empty or (a[CLOCKS] < 0).any().any():
        raise ValueError("Missing or negative complete five-clock history")
    g = a.groupby(GROUP, sort=True, as_index=False)[CLOCKS].mean()
    extra = (
        a.groupby(GROUP, sort=True)
        .agg(
            physical_wells=("well", "size"),
            acquisitions=("acquisition", "nunique"),
            sd48=("count48", "std"),
        )
        .reset_index()
    )
    return g.merge(extra, on=GROUP, validate="one_to_one").fillna({"sd48": 0.0})


def logistic(counts, capacity, horizon):
    """Fit the single rate in the exact reciprocal logistic recurrence at fixed K."""
    cells = np.asarray(counts, float) + 1
    k = np.broadcast_to(np.asarray(capacity, float), len(cells))
    offset = 1 / k
    centered = 1 / cells - offset[:, None]
    x, y = centered[:, :-1], centered[:, 1:]
    den = (x * x).sum(axis=1)
    phi = np.divide(
        (x * y).sum(axis=1), den, out=np.ones(len(cells)), where=den > 1e-20
    )
    # A finite ceiling avoids a reciprocal singularity in a short declining/increasing fit.
    residual = offset + np.clip(phi, 0.25, 3.0) ** horizon * centered[:, -1]
    absolute = 1 / np.maximum(residual, 1 / (cells[:, -1] * 8.0))
    return np.clip(np.log2(np.maximum(1.0, absolute) / cells[:, -1]), -5.0, 3.0)


def unit_capacity(a, factors, per_curve=False):
    """Select K from end points already visible at the forecast origin."""
    costs = []
    issued = []
    for mult in factors:

        def forecast(observed, horizon):
            scale = (
                (observed[:, -1] + 1) if per_curve else np.median(observed[:, -1] + 1)
            )
            return logistic(observed, scale * mult, horizon)

        errors = []
        for n, steps in ((3, 1), (3, 2), (4, 1)):
            pred = forecast(a[:, :n], steps)
            actual = np.log2((a[:, n + steps - 1] + 1) / (a[:, n - 1] + 1))
            errors.append(abs(pred - actual) / steps)
        costs.append(np.mean(errors, axis=0))
        issued.append(forecast(a, 2))
    return np.array(costs), np.array(issued)


def drug_balance(cost, drugs):
    return np.mean(
        [cost[:, drugs == key].mean(axis=1) for key in np.unique(drugs)], axis=0
    )


def trajectories(group):
    x = group[CLOCKS].to_numpy(float)
    log = np.log2(x + 1.0)
    drugs = group.drug.to_numpy(str)
    dose = group.dose.to_numpy(float)
    units = (
        group[["site", "plate", "line"]].astype(str).agg("|".join, axis=1).to_numpy(str)
    )
    out, _ = transient_bank(log, units, drugs, dose)
    details = {}
    for unit in np.unique(units):
        ix = np.flatnonzero(units == unit)
        z = x[ix]
        costs, options = unit_capacity(z, CAPACITIES)
        _, row_opts = unit_capacity(z, CAPACITIES, True)
        k = int(np.argmin(drug_balance(costs, drugs[ix])))
        best_rows = np.argmin(costs, axis=0)
        own = options[best_rows, np.arange(len(ix))]
        ctrl = dose[ix] == 0
        kc = int(np.argmin(costs[:, ctrl].mean(axis=1))) if ctrl.any() else k
        methods = {
            "logistic/shared_hindcast": options[k],
            "logistic/vehicle_capacity": options[kc],
            "logistic/individual_hindcast": own,
            "logistic/capacity_scaled_to_cell": row_opts[k],
            "logistic/infinite_capacity": options[-1],
            "logistic/finite_twofold": options[6],
        }
        for name, val in methods.items():
            out.setdefault(name, np.empty(len(x)))[ix] = val
        details[unit] = {
            "groups": len(ix),
            "shared_capacity_factor": str(CAPACITIES[k]),
            "vehicle_capacity_factor": str(CAPACITIES[kc]),
        }
    # Repetitions across plates and biological acquisitions share the cell state and exact exposure.
    peerkeys = group[["site", "line", "drug", "dose", "state"]].copy()
    peerkeys["early_rate"] = out["last_day"]
    own = out["last_day"]
    peers = peerkeys.groupby(["site", "line", "drug", "dose", "state"]).early_rate
    n = peers.transform("size").to_numpy()
    peer = np.divide(peers.transform("sum").to_numpy() - own, np.maximum(1, n - 1))
    out["peer/previous_day"] = np.where(n > 1, peer, own)
    out["peer/shrunk_previous_day"] = (own + out["peer/previous_day"]) / 2
    for name in ("logistic/shared_hindcast", "panel_ridge"):
        peerkeys["pred"] = out[name]
        pv = (
            peerkeys.groupby(["site", "line", "drug", "dose", "state"])
            .pred.transform("mean")
            .to_numpy()
        )
        out["peer/" + name] = (out[name] + pv) / 2
    out["kinetic/shared_capacity_transient"] = (
        out["logistic/shared_hindcast"] + out["panel_ridge"]
    ) / 2
    out["kinetic/shared_capacity_transient_peer"] = (
        out["peer/logistic/shared_hindcast"] + out["peer/panel_ridge"]
    ) / 2
    out["kinetic/without_capacity"] = out["peer/panel_ridge"]
    out["kinetic/without_transient"] = out["peer/logistic/shared_hindcast"]
    out["kinetic/without_hindcast"] = (
        out["logistic/finite_twofold"] + out["peer/panel_ridge"]
    ) / 2
    return out, details


def short_features(counts, group):
    x = np.log2(counts + 1)
    v = np.diff(x, axis=1)
    units = (
        group[["site", "plate", "line"]].astype(str).agg("|".join, axis=1).to_numpy(str)
    )
    features = [
        v[:, 0],
        v[:, 1],
        v.mean(axis=1),
        v[:, 1] - v[:, 0],
        x[:, -1],
        group.dose.eq(0).to_numpy(),
    ]
    grouped = np.zeros((len(x), 6))
    for unit in np.unique(units):
        idx = np.flatnonzero(units == unit)
        cv = idx[group.dose.to_numpy()[idx] == 0]
        if len(cv) == 0:
            cv = idx
        midpoint = np.median(x[idx, -1])
        grouped[idx] = np.column_stack(
            [
                x[idx, -1] - midpoint,
                np.full(len(idx), midpoint),
                np.full(len(idx), np.median(v[cv, 0])),
                np.full(len(idx), np.median(v[cv, 1])),
                v[idx, 1] - np.median(v[cv, 1]),
                np.full(len(idx), np.median(v[idx, 1] - v[idx, 0])),
            ]
        )
    return np.column_stack([*features, grouped])


def feature_packet(group, rules):
    counts = group[CLOCKS].to_numpy(float)
    logs = np.log2(counts + 1)
    velocity = np.diff(logs, axis=1)
    return np.column_stack(
        [
            short_features(counts[:, -3:], group),
            velocity,
            velocity[:, 2:] - velocity[:, :2],
            group.acquisitions,
            group.physical_wells,
            group.sd48 / (counts[:, -1] + 1),
            *[
                rules[k]
                for k in (
                    "panel_ridge",
                    "earlier_day_selection",
                    "control_common_shift",
                    "logistic/shared_hindcast",
                    "logistic/vehicle_capacity",
                    "logistic/individual_hindcast",
                    "logistic/infinite_capacity",
                    "peer/previous_day",
                    "kinetic/shared_capacity_transient_peer",
                )
            ],
        ]
    )


def historical_institution(site):
    return "Boston" if site == "Harvard" or site.startswith("Boston ") else site


def identifiers(group):
    return np.array(
        [
            json.dumps(
                [str(v) if i != 4 else float(v) for i, v in enumerate(row)],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for row in group[GROUP].itertuples(index=False, name=None)
        ]
    )
