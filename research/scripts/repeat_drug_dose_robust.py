"""Fit the sealed robust four-neighbor dose interpolation study."""

import argparse
import hashlib
import io
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from repeat_drug_dose import (
    bank,
    build_features,
    forecast,
    hill_basis,
    interpolation,
    neighbors,
    normalize,
    solve_mix,
    unit_weights,
)


def robust_states(t, probes, noise):
    """Fit bounded decreasing response states with a Student-t measurement model."""
    all_states = []
    all_log_weights = []
    for start in range(0, len(probes), 128):
        current = probes[start : start + 128, None, :]
        basis = hill_basis(t[start : start + 128])
        outer = basis[:, :, [0, 1, 3, 4]]
        lower = np.zeros(outer.shape[:2])
        amp = np.ones_like(lower)
        low_penalty = (noise / 0.5) ** 2
        high_penalty = (noise / 0.15) ** 2
        for _ in range(5):
            residual = (current - lower[:, :, None] - amp[:, :, None] * outer) / noise
            weight = 4 / (3 + residual**2)
            total = weight.sum(2) + low_penalty + high_penalty
            h = (weight * outer).sum(2) + high_penalty
            h2 = (weight * outer**2).sum(2) + high_penalty
            y = (weight * current).sum(2) + high_penalty
            hy = (weight * outer * current).sum(2) + high_penalty
            amp = np.clip(
                (hy - h * y / total) / np.maximum(h2 - h * h / total, 1e-8), 0, 1.7
            )
            lower = np.clip((y - h * amp) / total, -0.6, 1.5)
        residual = (current - lower[:, :, None] - amp[:, :, None] * outer) / noise
        ll = -2 * np.log1p(residual**2 / 3).sum(2) - 0.5 * (
            (lower / 0.5) ** 2 + ((lower + amp - 1) / 0.15) ** 2
        )
        all_states.append(lower + amp * basis[:, :, 2])
        all_log_weights.append(ll)
    return np.concatenate(all_states), np.concatenate(all_log_weights)


def robust_bank(d, features, grids, tr, q):
    site, drug, y = d["site"], d["drug"], d["target_train"]
    base = bank(d, features, tr, q)
    z = features[-1]
    clipped = np.clip(d["neighbors"], -0.25, 1.5)
    conc = d["concentrations_log10"]
    t = (conc - conc[:, :1]) / (conc[:, -1:] - conc[:, :1])
    base["bounded_interpolation"] = interpolation(t, clipped)[q]
    chemical = np.c_[
        site[:, None] == np.unique(site[tr]), drug[:, None] == np.unique(drug[tr])
    ]
    full = np.c_[z, chemical]
    for leaf in [7, 21]:
        reg = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.07,
            max_iter=150,
            max_leaf_nodes=leaf,
            l2_regularization=1,
            min_samples_leaf=18,
            random_state=31217,
        )
        base[f"absolute_boost_{leaf}"] = reg.fit(full[tr], y[tr]).predict(full[q])
    obs = np.c_[clipped, t[:, 1:4], conc[:, 2]]
    scaled = (obs - np.median(obs[tr], axis=0)) / np.maximum(
        np.std(obs[tr], axis=0), 0.08
    )
    for noise, (states, ll) in grids.items():
        posterior = normalize(
            ll[tr] - 2 * np.log1p(((states[tr] - y[tr, None]) / noise) ** 2 / 3)
        )
        global_prior = (posterior.sum(0) + 1) / (len(tr) + posterior.shape[1])
        center = np.zeros(len(y))
        for s in np.unique(site):
            src = site[tr] == s
            ps = (posterior[src].sum(0) + 25 * global_prior) / (src.sum() + 25)
            for key in np.unique(drug[site == s]):
                both = src & (drug[tr] == key)
                pr = (posterior[both].sum(0) + 12 * ps) / (both.sum() + 12)
                idx = (site == s) & (drug == key)
                center[idx] = (states[idx] * normalize(ll[idx] + np.log(pr))).sum(1)
        base[f"robust_shape_{noise}"] = center[q]
        residual = np.clip(y - center, -0.4, 0.4)
        delta = neighbors(scaled, residual, tr, q, site, drug)["knn_drug"]
        base[f"robust_shape_residual_{noise}"] = center[q] + delta
    return base


def predict(d):
    # Rebuild the previous published-in-project candidate unchanged as a direct comparator.
    old = forecast(d)
    old_values = dict(zip(old["names"], old["values"]))
    train = np.flatnonzero(d["training"])
    query = np.flatnonzero(~d["training"])
    families, site, y = d["family"], d["site"], d["target_train"]
    x = d["concentrations_log10"]
    t = (x - x[:, :1]) / (x[:, -1:] - x[:, :1])
    grids = {n: robust_states(t, d["neighbors"], n) for n in (0.05, 0.12)}
    features = build_features(d)
    fold = np.array(
        [
            int(hashlib.sha256(v.encode()).hexdigest()[:10], 16) % 4
            for v in families[train]
        ]
    )
    hist = {}
    for i in range(4):
        estimates = robust_bank(d, features, grids, train[fold != i], train[fold == i])
        for k, v in estimates.items():
            hist.setdefault(k, np.full(len(y), np.nan))[train[fold == i]] = v
    models = robust_bank(d, features, grids, train, query)
    keys = list(models)
    for tag, use in [
        ("robust_stack", keys),
        (
            "boosted_generic_stack",
            [
                k
                for k in keys
                if "chemical_hill" not in k and not k.startswith("robust_shape")
            ],
        ),
    ]:
        a = np.column_stack([hist[k][train] for k in use])
        b = np.column_stack([models[k] for k in use])
        joint = solve_mix(a, y[train], families[train])
        out = np.zeros(len(query))
        choose = out.copy()
        for s in np.unique(site[query]):
            cal = site[train] == s
            dest = site[query] == s
            n = len(np.unique(families[train][cal]))
            w = (
                n * solve_mix(a[cal], y[train][cal], families[train][cal]) + 20 * joint
            ) / (n + 20)
            out[dest] = b[dest] @ w
            loss = unit_weights(families[train][cal]) @ abs(
                a[cal] - y[train][cal, None]
            )
            choose[dest] = b[dest][:, loss.argmin()]
        models[tag] = out
        models[tag + "_choice"] = choose
    old_values.update(models)
    old.update(
        names=np.array(list(old_values)),
        values=np.array(list(old_values.values()), dtype="f4"),
    )
    return old


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs")
    p.add_argument("output")
    a = p.parse_args()
    with np.load(
        io.BytesIO(sys.stdin.buffer.read()) if a.inputs == "-" else a.inputs
    ) as f:
        d = dict(f)
    output = io.BytesIO() if a.output == "-" else a.output
    np.savez_compressed(output, **predict(d))
    if a.output == "-":
        sys.stdout.buffer.write(output.getvalue())
