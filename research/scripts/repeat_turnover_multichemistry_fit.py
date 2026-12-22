"""Fit equal-input early-to-late protein forecasts with fold-local kinetic calibration."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from repeat_dry_mass_models import booster, numerical
from repeat_turnover_multichemistry import SITES, fit_kinetic
from repeat_turnover_sparse_predict import public

TASKS = (
    "classical",
    "boosted",
    "tabicl",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
)


def calibration_folds(ids):
    return np.array(
        [
            int.from_bytes(hashlib.sha256(("F27/" + s).encode()).digest()[:8], "big")
            % 3
            for s in ids
        ]
    )


def fold_kinetics(q, y, hour, folds, excluded):
    use = folds != excluded
    curve, _ = fit_kinetic(q, y, use, hour)
    return use, curve


def mix_weights(y, oof):
    if oof.shape != (len(y), 3) or not np.isfinite(np.r_[y, oof.ravel()]).all():
        raise ValueError("Missing out-of-gene component estimate")
    choices = (
        np.array(
            [(a, b, 20 - a - b) for a in range(21) for b in range(21 - a)], dtype=float
        )
        / 20.0
    )
    loss = abs(oof @ choices.T - y[:, None]).mean(0)
    penalty = 0.003 * np.sqrt(50 / len(y)) * np.square(choices - 1 / 3).sum(1)
    return choices[np.argmin(loss + penalty)]


def issue(root, site, task, weights):
    base = root / "models"
    with np.load(base / (site + "_features.npz")) as z:
        ids = z["ids"]
        train = np.flatnonzero(z["train"])
        query = np.flatnonzero(z["test"])
        y = z["y"]
        hour = float(z["hour"])
        q = z["q"]
        if np.isfinite(y[query]).any() or set(ids[train]) & set(ids[query]):
            raise ValueError("Receiving 24-hour gene leakage")
        designs = {key: z[key] for key in ("full", "no_history", "no_evidence")}
        native = dict(zip(z["names"].tolist(), z["native"][query].T, strict=True))
    pred = {}
    oof = {}
    kinetic, _ = fit_kinetic(q, y, np.isin(np.arange(len(y)), train), hour)

    def predict(x, tr, qu, early, tag, only=None):
        w = np.full(len(tr), 1 / len(tr))
        if task == "classical":
            maps = numerical(x[tr], y[tr], x[qu], early[tr], early[qu], w)
        elif task == "boosted":
            maps = booster(x[tr], y[tr], x[qu], early[tr], early[qu], w)
        else:
            maps = {}
            for mode in [only] if only else ("direct", "residual"):
                residual = mode == "residual"
                forecasts = public(
                    x[tr],
                    y[tr] - early[tr] if residual else y[tr],
                    x[qu],
                    task,
                    weights,
                )
                maps.update(
                    {
                        mode + "/" + k: v + (early[qu] if residual else 0)
                        for k, v in forecasts.items()
                    }
                )
        return {tag + "/" + k: np.clip(v, 0, 1) for k, v in maps.items()}

    for tag, x in designs.items():
        pred.update(predict(x, train, query, kinetic, tag))
    if task == "classical":
        pred.update({"native/" + k: v for k, v in native.items()})
    if task in ("classical", "tabicl", "kumo_large"):
        folds = calibration_folds(ids[train])
        if len(set(folds)) != 3:
            raise ValueError("Three nonempty independent calibration folds required")
        cross = np.full(len(train), np.nan)
        for j in range(3):
            use, fold_prior = fold_kinetics(q[train], y[train], hour, folds, j)
            if task == "classical":
                cross[~use] = fold_prior[~use]
            else:
                mapped = np.full(len(y), np.nan)
                mapped[train] = fold_prior
                mode = "residual" if task == "tabicl" else "direct"
                p = predict(
                    designs["full"], train[use], train[~use], mapped, "full", only=mode
                )
                cross[~use] = p["full/" + mode + "/median"]
        if not np.isfinite(cross).all():
            raise ValueError("Incomplete independent development forecasts")
        oof["oof"] = cross
    methods = sorted(pred)
    bank = np.column_stack([pred[k] for k in methods])
    if not np.isfinite(bank).all() or bank.min() < 0 or bank.max() > 1:
        raise ValueError("Nonphysical retention forecast")
    np.savez_compressed(
        base / (site + "_" + task + ".npz"),
        ids=ids[query],
        train_ids=ids[train],
        names=np.array(methods),
        values=bank,
        **oof,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=SITES)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    issue(a.root, a.site, a.task, a.weights)
