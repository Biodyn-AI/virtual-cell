"""Conditional Gaussian-mixture median with gene-specific physical measurement errors."""

import argparse
import io
import sys

import numpy as np
from scipy.special import logsumexp, ndtr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

NOMINEE = "individual/k2/median"


def conditional_moments(x, noise, mu, cov):
    n, d = x.shape
    if noise.shape != x.shape or d > len(mu) or (noise < 0).any():
        raise ValueError("Invalid error or observed coordinates")
    total = np.broadcast_to(cov[:d, :d], (n, d, d)).copy()
    idx = np.arange(d)
    total[:, idx, idx] += noise
    sign, logdet = np.linalg.slogdet(total)
    if np.any(sign <= 0):
        raise ValueError("Non-positive observation covariance")
    inv = np.linalg.inv(total)
    gain = cov[:, :d] @ inv
    residual = x - mu[:d]
    means = mu + np.einsum("nij,nj->ni", gain, residual)
    posterior = cov - gain @ cov[:d]
    logdensity = -0.5 * (
        d * np.log(2 * np.pi)
        + logdet
        + np.einsum("ni,nij,nj->n", residual, inv, residual)
    )
    return means, posterior, logdensity


def fit_mixture(z, noise, k):
    global_cov = np.cov(z, rowvar=False) + np.eye(z.shape[1]) * 1e-4
    order = np.argsort(z[:, -1])
    groups = np.array_split(order, k)
    model = [
        (len(g) / len(z), np.mean(z[g], axis=0), global_cov.copy()) for g in groups
    ]
    last = -np.inf
    for _ in range(60):
        moments = [conditional_moments(z, noise, mu, cov) for _, mu, cov in model]
        logjoint = np.column_stack(
            [np.log(w) + e[2] for (w, _, _), e in zip(model, moments, strict=True)]
        )
        norm = logsumexp(logjoint, axis=1)
        resp = np.exp(logjoint - norm[:, None])
        updated = []
        for j, (means, post, _) in enumerate(moments):
            weight = resp[:, j]
            total = weight.sum()
            mu = np.average(means, axis=0, weights=weight)
            center = means - mu
            covariance = (
                center.T @ (weight[:, None] * center)
                + np.einsum("n,nij->ij", weight, post)
                + 2 * global_cov
            ) / (total + 2)
            eig, v = np.linalg.eigh((covariance + covariance.T) / 2)
            covariance = (v * np.maximum(eig, 1e-5)) @ v.T
            updated.append((total / len(z), mu, covariance))
        model = updated
        likelihood = norm.mean()
        if abs(likelihood - last) < 1e-6:
            break
        last = likelihood
    return model


def predict_mixture(model, x, noise):
    moments = [conditional_moments(x, noise, mu, cov) for _, mu, cov in model]
    logp = np.column_stack(
        [np.log(w) + v[2] for (w, _, _), v in zip(model, moments, strict=True)]
    )
    prob = np.exp(logp - logsumexp(logp, axis=1)[:, None])
    center = np.column_stack([v[0][:, -1] for v in moments])
    spread = np.sqrt(
        np.maximum(np.column_stack([v[1][:, -1, -1] for v in moments]), 1e-8)
    )
    lo = (center - 10 * spread).min(1)
    hi = (center + 10 * spread).max(1)
    for _ in range(42):
        mid = (lo + hi) / 2
        cumulative = np.sum(prob * ndtr((mid[:, None] - center) / spread), axis=1)
        lower = cumulative < 0.5
        lo = np.where(lower, mid, lo)
        hi = np.where(lower, hi, mid)
    return (lo + hi) / 2, np.sum(prob * center, axis=1)


def measurements(z, train):
    columns = []
    uncertainty = []
    for name in ("control6", "treated6", "physical_control24"):
        raw = z[name]
        n = np.isfinite(raw).sum(1)
        mean = np.nanmean(raw, 1)
        sq = np.nansum((raw - mean[:, None]) ** 2, 1)
        valid = train & (n > 1)
        prior = np.median(sq[valid] / (n[valid] - 1)) if valid.any() else 0.0
        variance = (sq + 2 * prior) / ((n + 1) * n)
        columns.append(mean)
        uncertainty.append(variance)
    return np.column_stack([*columns, z["treated24"]]), np.column_stack(
        [*uncertainty, np.zeros(len(train))]
    )


def models(z, folds):
    banks = {}
    y = z["treated24"]
    for fold in sorted(set(folds)):
        train = folds != fold
        query = ~train
        values, errors = measurements(z, train)
        values[query, -1] = np.nan
        scale = StandardScaler().fit(values[train])
        centered = scale.transform(values)
        errors = errors / scale.scale_**2
        for label, noise in [
            ("individual", errors),
            ("pooled", np.broadcast_to(np.mean(errors[train], 0), errors.shape)),
            ("zero", np.zeros_like(errors)),
        ]:
            for k in (1, 2, 3):
                fit = fit_mixture(centered[train], noise[train], k)
                median, average = predict_mixture(
                    fit, centered[query, :3], noise[query, :3]
                )
                for name, p in [("median", median), ("mean", average)]:
                    banks.setdefault(f"{label}/k{k}/{name}", np.full(len(y), np.nan))[
                        query
                    ] = np.clip(scale.mean_[-1] + scale.scale_[-1] * p, 0, 1)
        medians = np.c_[
            z["control24"],
            np.nanmedian(z["control6"], axis=1),
            np.nanmedian(z["treated6"], axis=1),
        ]
        for label, x in [
            ("control", medians[:, :1]),
            ("two_early", medians[:, 1:]),
            ("three_medians", medians),
            ("three_means_and_errors", np.c_[values[:, :3], errors[:, :3]]),
        ]:
            standard = StandardScaler().fit(x[train])
            reg = Ridge(alpha=1).fit(standard.transform(x[train]), y[train])
            banks.setdefault("ridge/" + label, np.full(len(y), np.nan))[query] = (
                np.clip(reg.predict(standard.transform(x[query])), 0, 1)
            )
    names = sorted(banks)
    bank = np.column_stack([banks[k] for k in names])
    if not np.isfinite(bank).all():
        raise ValueError("Incomplete conditional model output")
    return {"ids": z["ids"], "names": np.array(names), "values": bank, "fold": folds}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", choices=("fit",))
    cli.parse_args()
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as z:
        bank = models(z, z["fold"])
    out = io.BytesIO()
    np.savez_compressed(out, **bank)
    sys.stdout.buffer.write(out.getvalue())
