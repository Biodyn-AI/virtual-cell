"""Model dose-group count growth from two equally spaced observed measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.preprocessing import StandardScaler

FIELDS = ("site", "plate", "line", "drug", "dose")


def logistic_step(a, b, capacity):
    """Eliminate the latent constant growth rate from two observations in a logistic model."""
    a, b, k = np.broadcast_arrays(
        np.asarray(a, float), np.asarray(b, float), np.asarray(capacity, float)
    )
    if (a <= 0).any() or (b <= 0).any() or (k <= np.maximum(a, b)).any():
        raise ValueError("Logistic capacity must exceed both positive observations")
    next_population = k / (1 + (k / b - 1) ** 2 / (k / a - 1))
    return np.log2(next_population / b)


def delay_factor(tau):
    if tau == 0:
        return 1.0
    if tau < 0:
        raise ValueError("The drug onset time must be nonnegative")
    if np.isinf(tau):
        return 5 / 3

    # Change in integral of 1-exp(-t/tau) across consecutive 24-hour windows.
    def integral(start):
        return 24.0 + tau * np.exp(-start / tau) * np.expm1(-24 / tau)

    return integral(48) / integral(24)


def dose_groups(fields, observed, future):
    early = np.asarray(observed, float)
    if early.ndim != 2 or early.shape[1] != 2:
        raise ValueError("Need exactly two early counts per physical row")
    eligible = np.isfinite(early).all(1) & (early >= 0).all(1)
    if future is None:
        future = np.full(len(early), np.nan)
    f = pd.DataFrame({k: fields[k] for k in FIELDS})
    f["count24"], f["count48"] = early.T
    f["count72"] = future
    if np.any(np.asarray(future) < 0):
        raise ValueError("Negative future count")
    panel = (
        f[eligible]
        .groupby(list(FIELDS), sort=True, as_index=False)
        .agg(
            count24=("count24", "mean"),
            count48=("count48", "mean"),
            count72=("count72", "mean"),
            replicates=("count24", "size"),
            scored=("count72", "count"),
            sd48=("count48", "std"),
        )
    )
    return panel


def history(root):
    panels = []
    sources = [
        (root / "development/history_48.npz", None),
        (root / "prefix_48.npz", root / "truth_48.npz"),
    ]
    for source, future in sources:
        with np.load(source) as z:
            fields = {k: z[k] for k in FIELDS}
            # Prior projected inputs on their registered physical clocks are development only.
            early = 2 ** z["prefix"][:, [4, -1]] - 1
            if future:
                with np.load(future) as t:
                    if any(not np.array_equal(z[k], t[k]) for k in (*FIELDS, "well")):
                        raise ValueError("Unmatched physical wells")
                    y = t["actual"]
            else:
                y = z["actual"]
            keep = np.array(
                [
                    v
                    in (
                        "HTS001",
                        "HTS007",
                        "HTS031",
                        "Harvard",
                        "Düsseldorf",
                        "Boston dose objects",
                        "Boston repeat objects",
                    )
                    for v in z["site"]
                ]
            )
            # Meyer area and Boston's live-only channel have different endpoints.
            c72 = 2 ** (z["prefix"][:, -1] + y) - 1
            panels.append(
                dose_groups(
                    {k: v[keep] for k, v in fields.items()},
                    np.maximum(early[keep], 0),
                    np.maximum(c72[keep], 0),
                )
            )
    return pd.concat(panels, ignore_index=True)


def features(frame):
    f = frame.copy().reset_index(drop=True)
    if f.empty:
        raise ValueError("No treatment or vehicle groups")
    a, b = (f[k].to_numpy(float) + 1 for k in ("count24", "count48"))
    g = np.log2(b / a)
    cv = f["sd48"].fillna(0).to_numpy() / b
    capacity = np.empty(len(b))
    vehicle = np.empty(len(b))
    vehicle_present = np.empty(len(b))
    rank = np.empty(len(b))
    neighbor = np.empty(len(b))
    scale = np.empty(len(b))
    for _, group in f.groupby(["site", "plate", "line"]):
        ix = group.index.to_numpy()
        capacity[ix] = max(a[ix].max(), b[ix].max())
        scale[ix] = max(float(np.median(b[ix])), 1e-6)
        control = ix[f.loc[ix, "dose"].to_numpy() == 0]
        for _, exposure in group.groupby("drug"):
            j = exposure.sort_values("dose").index.to_numpy()
            ref = control if len(control) else j[:1]
            vehicle[j] = np.mean(g[ref])
            vehicle_present[j] = bool(len(control))
            rank[j] = np.linspace(0, 1, len(j)) if len(j) > 1 else 0
            for i, k in enumerate(j):
                near = j[np.abs(np.arange(len(j)) - i) == 1]
                neighbor[k] = np.median(g[near]) if len(near) else g[k]
    X = np.column_stack(
        [
            g,
            vehicle,
            g - vehicle,
            rank,
            neighbor,
            neighbor - g,
            np.log2(b / scale),
            b / capacity,
            a / capacity,
            np.log10(np.maximum(f["dose"], 1e-8)),
            cv,
            vehicle_present,
        ]
    )
    return dict(
        a=a, b=b, g=g, capacity=capacity, vehicle=vehicle, neighbor=neighbor, X=X
    )


def mechanism(z, factor, tau):
    rate = logistic_step(z["a"], z["b"], z["capacity"] * factor)
    return rate + (delay_factor(tau) - 1) * (z["g"] - z["vehicle"])


def weights(frame):
    """Give each acquisition equal mass, then its lines/plates, compounds and dose groups."""
    u = ["site", "plate", "line"]
    counts = frame.groupby([*u, "drug"])["dose"].transform("size")
    ndrugs = frame.groupby(u)["drug"].transform("nunique")
    units = (
        frame[["plate", "line"]]
        .astype(str)
        .agg("/".join, axis=1)
        .groupby(frame["site"])
        .transform("nunique")
    )
    w = 1 / (counts * ndrugs * units)
    return (w / w.mean()).to_numpy()


def capacity_from_doses(frame, z):
    """Select a shared density limit from interior-dose prediction at the observed 48-hour time."""
    choices = np.array([1.1, 1.5, 2.0, 4.0, 64.0])
    selected = np.full(len(frame), 64.0)
    diagnostics = {}
    for site, sub in frame.groupby("site"):
        curves = []
        for _, exposure in sub[sub.dose > 0].groupby(["plate", "line", "drug"]):
            idx = exposure.sort_values("dose").index.to_numpy()
            if len(idx) < 3:
                continue
            logdose = np.log(exposure.loc[idx, "dose"].to_numpy())
            frac = (logdose[1:-1] - logdose[:-2]) / (logdose[2:] - logdose[:-2])
            curves.append((idx, frac))
        if not curves:
            diagnostics[site] = dict(factor=64.0, curves=0)
            continue
        scores = []
        for factor in choices:
            cap = factor * z["capacity"]
            # In logit space logistic growth has a constant increment over 24 hours.
            first = np.log(z["a"] / (cap - z["a"]))
            last = np.log(z["b"] / (cap - z["b"]))
            inc = last - first
            errs = []
            for idx, frac in curves:
                middle = idx[1:-1]
                interp = (1 - frac) * inc[idx[:-2]] + frac * inc[idx[2:]]
                predicted = cap[middle] / (
                    1 + np.exp(np.clip(-first[middle] - interp, -700, 700))
                )
                errs.append(np.mean(abs(np.log2(predicted / z["b"][middle]))))
            scores.append(np.mean(errs))
        factor = choices[np.argmin(scores)]
        selected[sub.index] = factor
        diagnostics[site] = dict(
            factor=float(factor),
            curves=len(curves),
            scores=dict(zip(map(str, choices), map(float, scores))),
        )
    return selected, diagnostics


def model_bank(z, frame, train, query):
    m = frame[train]
    y = np.log2((m["count72"].to_numpy() + 1) / (m["count48"].to_numpy() + 1))
    w = weights(m)
    base = {
        "persistence": np.zeros(len(frame)),
        "previous_rate": z["g"],
        "absolute_increment": np.log2(np.maximum(1, 2 * z["b"] - z["a"]) / z["b"]),
        "neighbor_rate": z["neighbor"],
        "mean_self_neighbor": (z["neighbor"] + z["g"]) / 2,
    }
    for factor in (1.1, 1.5, 2.0, 4.0, 64.0):
        for tau in (0.0, 12.0, 24.0, 48.0, np.inf):
            base[f"density_{factor}/delay_{tau}"] = mechanism(z, factor, tau)
    options = [k for k in base if k.startswith("density")]
    picked = min(
        options, key=lambda k: float(np.average(abs(y - base[k][train]), weights=w))
    )
    observed_factor, _ = capacity_from_doses(frame, z)
    for tau in (0.0, 24.0):
        base[f"early_dose_capacity_{tau}"] = mechanism(z, observed_factor, tau)
    # A fast vehicle's growth cannot continue indefinitely. Evaluate this dependency explicitly.
    # Bounded density pressure depends only on the observed control doubling per interval.
    fast = np.maximum(z["vehicle"] - 0.5, 0.0)
    observed_pressure = 1.15 + 1.0 / (0.03 + fast**2)
    for tau in (0.0, 24.0):
        base[f"vehicle_density_{tau}"] = mechanism(z, observed_pressure, tau)
    physical = base[picked]
    base["selected_kinetics"] = physical
    scaled = StandardScaler().fit(z["X"][train], sample_weight=w).transform(z["X"])
    for alpha in (1.0, 10.0, 100.0):
        for label, offset in (("direct", np.zeros(len(frame))), ("residual", physical)):
            fit = Ridge(alpha=alpha).fit(
                scaled[train], y - offset[train], sample_weight=w
            )
            base[f"ridge/{label}/{alpha}"] = offset + fit.predict(scaled)
    # A single-well/curve rate fitted across independent source acquisitions.
    for j in (1, 3):
        X = np.c_[z["g"], np.log2(z["b"]), np.log2(z["b"] / z["capacity"])][:, :j]
        ridge = Ridge(alpha=10).fit(X[train], y, sample_weight=w)
        base[f"self_ridge_{j}"] = ridge.predict(X)
    robust = HuberRegressor(alpha=0.02, epsilon=1.35, max_iter=600).fit(
        scaled[train], y, sample_weight=w
    )
    base["direct_huber"] = robust.predict(scaled)
    base["kinetics_and_direct_ridge"] = 0.5 * (physical + base["ridge/direct/10.0"])
    base["kinetic_ridge_and_huber"] = 0.5 * (
        base["ridge/residual/10.0"] + base["direct_huber"]
    )
    return {k: v[query] for k, v in base.items()}, picked


def develop(root, out):
    frame = history(root)
    z = features(frame)
    institution = np.where(
        frame.site.str.startswith("HTS"),
        "Vanderbilt",
        np.where(frame.site == "Düsseldorf", "Düsseldorf", "Boston region"),
    )
    ok = (frame.dose.to_numpy() > 0) & (frame.scored.to_numpy() > 0)
    reports = {}
    for hold in sorted(set(institution)):
        train = (institution != hold) & ok
        query = (institution == hold) & ok
        pred, picked = model_bank(z, frame, train, query)
        q = frame[query].copy()
        y = np.log2((q.count72.to_numpy() + 1) / (q.count48.to_numpy() + 1))
        by = {}
        for site in sorted(set(q.site)):
            take = (q.site == site).to_numpy()
            w = weights(q[take])
            by[site] = dict(
                groups=int(take.sum()),
                mae={
                    k: float(np.average(abs(v[take] - y[take]), weights=w))
                    for k, v in pred.items()
                },
            )
        reports[hold] = dict(selected=picked, held=by)
    out.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    develop(a.root, a.output)
