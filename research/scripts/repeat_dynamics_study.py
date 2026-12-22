"""Fit, seal and evaluate cross-laboratory forecasts for an observed sister pair."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from repeat_dynamics_data import partition
from repeat_dynamics_model import produce, inputs


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_weights(groups):
    _, idx, count = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / count[idx]
    return w / w.sum()


def mixture(P, y, w):
    n = P.shape[1]
    center = np.full(n, 1 / n)

    def objective(v):
        residual = P @ v - y
        return float(
            np.sum(w * residual**2) + 0.0005 * np.sum((v - center) ** 2)
        ), 2 * P.T @ (w * residual) + 0.001 * (v - center)

    fit = minimize(
        objective,
        center,
        method="SLSQP",
        jac=True,
        bounds=[(0, 1)] * n,
        constraints=[dict(type="eq", fun=lambda a: a.sum() - 1)],
        options={"ftol": 1e-10, "maxiter": 200},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    wt = np.maximum(0, fit.x)
    return wt / wt.sum()


def historical_rule(sources):
    preds = []
    ys = []
    ws = []
    for i, (groups, pairs) in enumerate(sources):
        mask = partition("historic-fold-v1", groups)
        x, y, ii = inputs(pairs[~mask])
        g = groups[~mask][ii]
        # Bound worker memory; selection is independent of follow-up and label.
        k = np.random.default_rng(128).choice(len(y), min(len(y), 15000), replace=False)
        pred = produce([sources[1 - i]], (groups[mask], pairs[mask]), x[k])
        preds.append(pred)
        ys.append(y[k])
        ws.append(group_weights(g[k]) / 2)
    y = np.concatenate(ys)
    w = np.concatenate(ws)
    bank = {k: np.concatenate([p[k] for p in preds]) for k in preds[0]}
    generic = [
        k for k in bank if k.startswith(("local_", "pooled_")) or k == "age_only"
    ]
    transform = lambda keys: np.column_stack([bank[k] for k in keys])
    a = mixture(transform(generic), y, w)
    mechanistic = min(
        [k for k in bank if k.startswith("clock_")],
        key=lambda k: (np.sum(w * (bank[k] - y) ** 2), k),
    )
    full = mixture(np.column_stack((transform(generic) @ a, bank[mechanistic])), y, w)
    # Both terms retain at least one fifth weight in the prespecified model.
    return dict(
        generic=generic,
        weight=a.tolist(),
        kinetic=mechanistic,
        kinetic_weight=float(np.clip(full[1], 0.2, 0.8)),
    )


def apply_rule(pred, rule):
    direct = np.column_stack([pred[k] for k in rule["generic"]]) @ rule["weight"]
    kin = pred[rule["kinetic"]]
    weight = rule["kinetic_weight"]
    pred["generic_stack"] = direct
    pred["equal_mix"] = 0.5 * (direct + kin)
    pred["paired_clock_stack"] = (1 - weight) * direct + weight * kin
    pred["independent_clock_ablation"] = (1 - weight) * direct + weight * pred[
        "age_only"
    ]
    return pred


def freeze(folder):
    with np.load(folder / "development.npz") as z:
        sources = [(z[k + "_id"][:, 1], z[k + "_pairs"]) for k in ("min", "clemson")]
    rule = historical_rule(sources)
    seal = {
        "rule": rule,
        "historical_sha256": sha(folder / "development.npz"),
        "inputs": {},
        "forecasts": {},
    }
    for panel in ("hct", "tet"):
        path = folder / f"{panel}_inputs.npz"
        with np.load(path) as z:
            pred = apply_rule(
                produce(sources, (z["cal_id"][:, 1], z["cal_pairs"]), z["x"]), rule
            )
            if np.intersect1d(z["groups"], z["cal_id"][:, 1]).size:
                raise ValueError("Family leakage")
            if not all(np.isfinite(v).all() for v in pred.values()):
                raise ValueError("Nonfinite predictions")
            saved = folder / f"{panel}_forecasts.npz"
            np.savez_compressed(
                saved,
                methods=np.array(list(pred)),
                probabilities=np.stack(list(pred.values())),
                keys=z["keys"],
            )
        seal["inputs"][panel] = sha(path)
        seal["forecasts"][panel] = sha(saved)
    (folder / "forecast_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    print({k: rule[k] for k in ("kinetic", "kinetic_weight")}, flush=True)


def evaluate(folder):
    seal = json.loads((folder / "forecast_seal.json").read_text())
    output = {}
    for panel in ("hct", "tet"):
        get = lambda kind: folder / f"{panel}_{kind}.npz"
        if (
            sha(get("inputs")) != seal["inputs"][panel]
            or sha(get("forecasts")) != seal["forecasts"][panel]
        ):
            raise ValueError("Sealed input or forecast differs")
        with (
            np.load(get("inputs")) as z,
            np.load(get("forecasts")) as bank,
            np.load(get("outcomes")) as truth,
        ):
            assert np.array_equal(z["keys"], bank["keys"]) and np.array_equal(
                bank["keys"], truth["keys"]
            )
            valid = np.isfinite(truth["observed"])
            y = truth["observed"][valid]
            P = bank["probabilities"][:, valid]
            g = z["groups"][valid]
            r = z["rep"][valid]
            x = z["x"][valid]
            methods = bank["methods"].tolist()
            candidate = methods.index("paired_clock_stack")
            other = np.array([i for i in range(len(methods)) if i != candidate])
            raw = (P - y) ** 2

            def units(loss):
                out = []
                for rep in np.unique(r):
                    mask = r == rep
                    labels = np.unique(g[mask])
                    out.append(
                        np.asarray(
                            [loss[:, mask & (g == group)].mean(1) for group in labels]
                        )
                    )
                return out

            error = units(raw)
            central = np.mean([v.mean(0) for v in error], axis=0)
            best = other[np.argmin(central[other])]
            rng = np.random.default_rng(491)
            sampled = np.mean(
                [
                    v[rng.integers(len(v), size=(4000, len(v)))].mean(axis=1)
                    for v in error
                ],
                axis=0,
            )
            gain = sampled[:, other].min(1) - sampled[:, candidate]
            aucs = [float(roc_auc_score(y, p)) for p in P]
            shuffled = []
            strata = [
                np.flatnonzero((r == rep) & (x[:, 0] == age))
                for rep in np.unique(r)
                for age in np.unique(x[:, 0])
            ]
            for _ in range(99):
                q = P[candidate].copy()
                for ids in strata:
                    q[ids] = q[rng.permutation(ids)]
                shuffled.append(
                    np.mean([v.mean() for v in units((q - y)[None, :] ** 2)])
                )
            out = dict(
                raw_visits=len(valid),
                visits=len(y),
                founders=len(set(g)),
                recordings=len(set(r)),
                positive_visits=int(y.sum()),
                seen_sister_visits=int(np.isfinite(x[:, 1]).sum()),
                candidate="paired_clock_stack",
                best=methods[best],
                brier=dict(zip(methods, central)),
                auc=dict(zip(methods, aucs)),
                gain=float(central[best] - central[candidate]),
                reselected_ci=np.quantile(gain, [0.025, 0.975]).tolist(),
                fixed_best_ci=np.quantile(
                    sampled[:, best] - sampled[:, candidate], [0.025, 0.975]
                ).tolist(),
                age_only_gain=float(
                    central[methods.index("age_only")] - central[candidate]
                ),
                independent_ablation_gain=float(
                    central[methods.index("independent_clock_ablation")]
                    - central[candidate]
                ),
                shuffled_sister_gain=float(np.mean(shuffled) - central[candidate]),
                per_recording={
                    str(rep): dict(zip(methods, err.mean(0)))
                    for rep, err in zip(np.unique(r), error)
                },
            )
            output[panel] = out
            print(
                panel,
                out["visits"],
                out["founders"],
                central[candidate],
                methods[best],
                central[best],
                out["reselected_ci"],
                flush=True,
            )
    (folder / "scores.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "score"])
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    (freeze if a.stage == "freeze" else evaluate)(a.folder)
