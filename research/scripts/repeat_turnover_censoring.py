"""Model early isotope nondetection and issue conditional 24-hour retention estimates."""

import argparse
import warnings
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from repeat_turnover_timed import safe_logit
from repeat_turnover_timed_predict import foundation

NOMINEE = "censoring/fixed_three"
TASKS = (
    "numeric",
    "tabicl",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
    "boosted",
)


def channel_features(
    early, old, new, old_peptides=None, new_peptides=None, searched=None
):
    if early.shape != old.shape or old.shape != new.shape or early.ndim != 2:
        raise ValueError("Different channel shapes")
    old = np.where(old > 0, old, np.nan)
    new = np.where(new > 0, new, np.nan)
    active = (np.isfinite(early) | np.isfinite(old) | np.isfinite(new)).any(0)
    if not active.any():
        raise ValueError("No early measurements")
    early, old, new = [v[:, active] for v in (early, old, new)]
    channels = np.full_like(old, np.nan)
    ranks = []
    for j in range(old.shape[1]):
        o, n = old[:, j], new[:, j]
        op, npres = np.isfinite(o), np.isfinite(n)
        if not (op.any() and npres.any()):
            continue
        common = op & npres & np.isfinite(early[:, j])
        shift = (
            np.median(safe_logit(early[common, j]) - np.log(o[common] / n[common]))
            if common.any()
            else 0
        )
        # The detection floor and response factor use early ion signals only.
        oi = np.where(op, o, 0.5 * np.quantile(o[op], 0.01))
        ni = np.where(npres, n, 0.5 * np.quantile(n[npres], 0.01))
        seen = op | npres
        channels[seen, j] = expit(np.log(oi[seen] / ni[seen]) + shift)
    for arr in (old, new):
        rank = np.full_like(arr, np.nan)
        for j in range(arr.shape[1]):
            finite = np.isfinite(arr[:, j])
            if finite.any():
                rank[finite, j] = (rankdata(arr[finite, j]) - 0.5) / finite.sum()
        ranks.append(rank)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanmean(np.where(np.isfinite(early), early, channels), 1)
        cols = [
            q,
            np.nanmean(channels, 1),
            np.nanstd(channels, 1),
            *map(lambda a: np.nanmean(a, 1), ranks),
            np.isfinite(old).mean(1),
            np.isfinite(new).mean(1),
            np.mean(np.isfinite(old) & ~np.isfinite(new), 1),
            np.mean(~np.isfinite(old) & np.isfinite(new), 1),
            q - np.nanmean(early, 1),
        ]
        if old_peptides is not None:
            for a in (old_peptides, new_peptides, searched):
                cols.append(np.nanmean(np.log1p(a[:, active]), 1))
    v = np.column_stack(cols)
    if not np.isfinite(q).all():
        raise ValueError("Eligible early gene has no quantitative signal")
    return np.c_[np.nan_to_num(v, nan=-2.0), ~np.isfinite(v)], q


def archived_channels(external, site):
    import pandas as pd
    from repeat_turnover_external_data import SWISS

    prefixes = (
        [v[0] for v in SWISS.values()]
        if site == "swiss"
        else [f"LMH_VEH_T06_R{i}" for i in (1, 2, 3)]
    )
    old = "L" if site == "swiss" else "M"
    labels = [f"Intensity {c} {p}" for c in (old, "H") for p in prefixes]
    qc = ["Only identified by site", "Reverse", "Potential contaminant"]
    f = pd.read_csv(
        external / "source" / f"{site}_proteinGroups.txt",
        sep="\t",
        usecols=["Gene names", *qc, *labels],
        dtype={"Gene names": str},
        keep_default_na=False,
    )
    genes = f["Gene names"].map(
        lambda x: {s.upper().strip() for s in x.split(";") if s.strip()}
    )
    good = (f[qc] == "").all(axis=1) & (genes.map(len) == 1)
    f = f.loc[good, labels].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)
    f["gene"] = [next(iter(g)) for g in genes[good]]
    f = f.groupby("gene").median()
    with np.load(external / f"{site}_blind.npz") as z:
        aligned = (
            f.reindex(z["gene"]).to_numpy().reshape(len(z["gene"]), 2, len(prefixes))
        )
        return z["gene"], channel_features(
            z["early"][:, : len(prefixes)], aligned[:, 0], aligned[:, 1]
        )


def gene_order(physical, issued):
    """Match the timed model's uppercase gene keys while retaining the deposition's physical rows."""
    source = [str(g).strip().upper() for g in physical]
    target = [str(g).strip().upper() for g in issued]
    if len(set(source)) != len(source) or len(set(target)) != len(target):
        raise ValueError("Gene identifier collision after case normalization")
    lookup = {name: index for index, name in enumerate(source)}
    return [lookup[name] for name in target]


def prepare(root, external, site):
    if site in ("swiss", "dundee"):
        gene, (channels, censored) = archived_channels(external, site)
    else:
        with np.load(root / f"{site}_blind.npz") as z:
            gene = z["gene"]
            channels, censored = channel_features(
                z["early"],
                z["old_intensity"],
                z["new_intensity"],
                z["old_peptides"],
                z["new_peptides"],
                z["searched_peptides"],
            )
    with (
        np.load(root / "features" / f"{site}.npz") as z,
        np.load(root / "graph" / f"{site}_full.npz") as g,
    ):
        order = gene_order(gene, z["ids"])
        c = channels[order]
        q = censored[order]
        local = g["local"]
        plain = np.c_[z["x"], np.nan_to_num(local, nan=-2), ~np.isfinite(local)]
        path = root / "censoring" / f"{site}_features.npz"
        np.savez_compressed(
            path,
            ids=z["ids"],
            y=z["y"],
            fit=z["fit"],
            role=z["role"],
            x=np.c_[plain, c],
            censored=q,
            kinetic=q ** (24 / float(z["time"])),
            baseline=z["x"][:, 4],
        )
        print(site, len(order), np.mean(abs(q - z["x"][:, 0])), flush=True)


def issue(root, site, task, weights):
    with np.load(root / "censoring" / f"{site}_features.npz") as z:
        fit, q = z["fit"], ~z["role"]
        x, y = z["x"], z["y"]
        b = z["kinetic"]
        if np.isfinite(y[q]).any():
            raise ValueError("Disclosed held protein")
        if task in ("tabicl", "tabdpt"):
            bank = foundation(x[fit], y[fit], x[q], b[fit], b[q], task, weights)
        elif task == "numeric":
            from sklearn.linear_model import Ridge
            from sklearn.ensemble import (
                ExtraTreesRegressor,
                HistGradientBoostingRegressor,
            )
            from sklearn.neighbors import KNeighborsRegressor
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            bank = {"raw_early": z["censored"][q], "single_rate": b[q]}
            for name, m in [
                ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=15))),
                (
                    "neighbors",
                    make_pipeline(
                        StandardScaler(),
                        KNeighborsRegressor(
                            n_neighbors=min(25, fit.sum()), weights="distance"
                        ),
                    ),
                ),
                (
                    "extra",
                    ExtraTreesRegressor(
                        n_estimators=140, min_samples_leaf=4, n_jobs=2, random_state=42
                    ),
                ),
                (
                    "boost_abs",
                    HistGradientBoostingRegressor(
                        loss="absolute_error",
                        max_iter=180,
                        min_samples_leaf=12,
                        random_state=42,
                    ),
                ),
            ]:
                for tag, base in [("direct", np.zeros(len(b))), ("residual", b)]:
                    bank[name + "/" + tag] = np.clip(
                        m.fit(x[fit], y[fit] - base[fit]).predict(x[q]) + base[q], 0, 1
                    )
        elif task == "boosted":
            from catboost import CatBoostRegressor
            from lightgbm import LGBMRegressor
            from xgboost import XGBRegressor

            models = {
                "cat": CatBoostRegressor(
                    iterations=500,
                    loss_function="MAE",
                    depth=6,
                    thread_count=2,
                    allow_writing_files=False,
                    verbose=False,
                    random_seed=42,
                ),
                "lightgbm": LGBMRegressor(
                    n_estimators=400,
                    learning_rate=0.04,
                    num_leaves=20,
                    objective="regression_l1",
                    verbosity=-1,
                    n_jobs=2,
                    random_state=42,
                ),
                "xgboost": XGBRegressor(
                    n_estimators=400,
                    max_depth=4,
                    learning_rate=0.04,
                    n_jobs=2,
                    random_state=42,
                ),
            }
            bank = {
                k: np.clip(v.fit(x[fit], y[fit]).predict(x[q]), 0, 1)
                for k, v in models.items()
            }
        else:
            import torch
            from repeat_kumo_regression import kumo_predict

            torch.set_num_threads(2)
            bank = kumo_predict(
                x[fit], y[fit], x[q], weights, size=task.split("_")[1], chunk=192
            )
            bank = {task + "/" + k: np.clip(v, 0, 1) for k, v in bank.items()}
        vals = np.column_stack(list(bank.values()))
        if not np.isfinite(vals).all():
            raise ValueError("Nonfinite issued predictions")
        out = root / "censoring" / f"{site}_{task}.npz"
        if out.exists():
            raise FileExistsError(out)
        np.savez_compressed(
            out,
            ids=z["ids"][q],
            anchors=z["ids"][fit],
            names=np.array(["censoring/" + k for k in bank]),
            values=vals,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site")
    p.add_argument("task", choices=("prepare", *TASKS))
    p.add_argument("--weights", type=Path)
    p.add_argument("--external", type=Path)
    a = p.parse_args()
    if a.task == "prepare":
        prepare(a.root, a.external, a.site)
    else:
        issue(a.root, a.site, a.task, a.weights)
