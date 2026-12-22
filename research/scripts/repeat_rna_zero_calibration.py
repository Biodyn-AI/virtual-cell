"""Cross-laboratory RNA forecasting when the receiver supplies only earlier measurements."""

import numpy as np
from repeat_rna_splicing_uncertainty import conditional_normal, fold
from repeat_rna_splicing_model import fractions, features, physics_bank
from repeat_rna_splicing_issue import conventional_estimators


def rank_features(reference, x):
    ranked = np.empty_like(x, dtype=float)
    for j in range(x.shape[1]):
        order = np.sort(reference[:, j])
        ranked[:, j] = (
            np.searchsorted(order, x[:, j], side="left")
            + np.searchsorted(order, x[:, j], side="right")
        ) / (2 * len(order))
    return ranked


def latent_extrapolation(counts, bands, corrected):
    n = counts[:, [0, 4]] + counts[:, [1, 5]]
    p = (counts[:, [0, 4]] + 0.5) / (n + 1)
    z = np.log(p)
    var = (1 - p) / ((n + 1) * p)
    depth = np.mean(np.log1p(n), axis=1)
    cuts = np.quantile(depth, np.linspace(0, 1, bands + 1)[1:-1])
    membership = np.searchsorted(cuts, depth)
    out = np.empty(len(z))
    for group in np.unique(membership):
        pick = membership == group
        rows = z[pick]
        uncert = var[pick] if corrected else np.zeros_like(rows)
        center = rows.mean(axis=0)
        cov = np.cov(rows.T) + np.eye(2) * 1e-4
        for _ in range(12):
            _, means, vc = conditional_normal(rows, uncert, center, cov)
            center = means.mean(axis=0)
            d = means - center
            v = vc.mean(axis=0) + d.T @ d / len(d)
            ev, vec = np.linalg.eigh((v + v.T) / 2)
            cov = (vec * np.maximum(ev, 1e-5)) @ vec.T
        _, means, _ = conditional_normal(rows, uncert, center, cov)
        out[pick] = np.exp(np.clip(2 * means[:, 1] - means[:, 0], -40, 0))
    return out


def evaluate(packet):
    counts, sites, genes, y = [
        packet[k] for k in ("train_counts", "train_sites", "train_genes", "train_y")
    ]
    split = np.array([fold(k) for k in genes])
    x, exponential = features(counts, sites)
    _, s0 = fractions(counts[:, :4])
    _, s2 = fractions(counts[:, 4:])
    out = {
        "raw/exponential": exponential,
        "raw/persistence": s2,
        "raw/linear": np.clip(2 * s2 - s0, 0, 1),
    }
    for site in np.unique(sites):
        receiver = sites == site
        for bands in (1, 8):
            for correction in (False, True):
                name = (
                    f"latent/depth{bands}_{'corrected' if correction else 'ordinary'}"
                )
                out.setdefault(name, np.full(len(y), np.nan))[receiver] = (
                    latent_extrapolation(counts[receiver], bands, correction)
                )
        for omit in range(4):
            train = (~receiver) & (split != omit)
            test = receiver & (split == omit)
            if set(genes[train]) & set(genes[test]):
                raise ValueError("A forecast gene occurs in supervised training")
            physical, _ = physics_bank(
                counts[train], y[train], sites[train], counts[test]
            )
            for name, v in physical.items():
                out.setdefault(name, np.full(len(y), np.nan))[test] = v
            xtrain, xquery = x[train], x[test]
            for repr_name, fit, q in (
                ("absolute", xtrain, xquery),
                (
                    "within_assay_rank",
                    rank_features(xtrain, xtrain),
                    rank_features(x[receiver], xquery),
                ),
            ):
                for response in ("direct", "log_correction"):
                    # For a saturated zero calibration fraction a small fixed bound
                    # keeps the log correction finite; the held fraction is never read.
                    target = (
                        y[train]
                        if response == "direct"
                        else np.log(
                            np.maximum(y[train], 1e-4)
                            / np.maximum(exponential[train], 1e-4)
                        )
                    )
                    for model_name, model in conventional_estimators(
                        train.sum()
                    ).items():
                        name = f"{repr_name}/{response}/{model_name}"
                        v = model.fit(fit, target).predict(q)
                        if response == "log_correction":
                            v = exponential[test] * np.exp(np.clip(v, -12, 12))
                        out.setdefault(name, np.full(len(y), np.nan))[test] = np.clip(
                            v, 0, 1
                        )
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError("Missing opposite-laboratory forecasts")
    return out, split
