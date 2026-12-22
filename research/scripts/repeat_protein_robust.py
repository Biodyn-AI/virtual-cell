"""Fit multi-assay predictors to signed abundance residuals using precision-weighted smooth absolute loss."""

import io
import sys
import tarfile
import warnings
import numpy as np
from repeat_protein import safe_mean, fill
from repeat_protein_fresh import (
    residual_features,
    standardized,
    group_coefficients,
    local,
    fit,
)

NOMINEE = "conditional_median_mixture"


def robust_site(x, y, held, prior, penalty, delta, precision, intercept_only=False):
    """IRLS for pseudo-Huber residuals, keeping the partial-pooling slope prior fixed."""
    mask = np.isfinite(y)
    weights = mask * precision
    slope = prior.copy()
    for step in range(12):
        n = np.maximum(weights.sum(0), 1e-8)
        xm = (x * weights[..., None]).sum(0) / n[:, None]
        ym = (fill(y) * weights).sum(0) / n
        z = x - xm
        if not (intercept_only and step):
            gram = np.einsum("ngk,ngl,ng->gkl", z, z, weights)
            gram += np.eye(x.shape[-1]) * (penalty + 0.000001)
            rhs = np.einsum("ngk,ng,ng->gk", z, fill(y - ym), weights) + penalty * prior
            slope = np.linalg.solve(gram, rhs[..., None])[..., 0]
        intercept = ym - (xm * slope).sum(-1)
        error = fill(y - (x * slope).sum(-1) - intercept)
        # A smooth absolute loss prevents hard rejection of a precise but
        # unusual biological observation. Infinite delta recovers least squares.
        weights = mask * precision / np.sqrt(1 + (error / delta) ** 2)
    return intercept + (held * slope).sum(-1)


def robust_bank(src, q):
    f, _, hist = residual_features(src, q)
    c = q["cal"]
    h = ~c
    xx = np.concatenate([f[:, :, :1], fill(hist)], -1)
    valid = np.isfinite(hist).any(-1)
    y, mu, scale = standardized(np.where(valid[c], q["y"], np.nan))
    prior = group_coefficients(xx[c], y, np.zeros(len(mu), int))
    runs = q["runs"]
    noise = np.abs(runs[:, 0] - runs[:, 1]) / scale
    typical = np.nanmedian(np.where(np.isfinite(y), noise, np.nan), axis=0)
    if not np.isfinite(typical).any():
        raise ValueError("No paired calibration measurements")
    typical = np.where(np.isfinite(typical), typical, np.nanmedian(typical))
    groups = np.digitize(typical, np.quantile(typical, [1 / 3, 2 / 3]))
    discrepancy = np.where(np.isfinite(noise), noise, np.maximum(0.5, typical)[None])
    precision = 1 / (1 + (discrepancy / 0.8) ** 2)
    # Normalize precision per target to preserve the same nominal strength of
    # coefficient shrinkage across proteins with different assay reliability.
    precision /= np.maximum(
        safe_mean(np.where(np.isfinite(y), precision, np.nan)), 0.02
    )
    preds = {}
    for pen in (4, 12, 32):
        preds["square_" + str(pen)] = mu + scale * local(y, xx[c], xx[h], prior, pen)
    for name, p in (("unit", np.ones_like(y)), ("pair", precision)):
        for delta in (0.25, 0.7, 1.5, np.inf):
            for pen in (4, 12, 32):
                pred = robust_site(xx[c], y, xx[h], prior, pen, delta, p)
                preds[f"{name}_{delta}_{pen}"] = mu + scale * pred
        r = robust_site(xx[c], y, xx[h], prior, 12, 0.7, p, True)
        preds[name + "_robust_intercept"] = mu + scale * r
    return preds, groups


def historical_mixture(studies, names):
    """Learn smooth group-specific method weights with equal weight per study."""

    def weights(risk):
        risk = risk - risk.min(0)
        w = np.exp(-risk / 0.003)
        return w / np.maximum(w.sum(0), 1e-12)

    studies_risks = []
    for losses, group in studies:
        rr = []
        for k in names:
            v = losses[k]

            def average(matrix):
                count = np.isfinite(matrix).sum(1)
                ok = count > 0
                return (
                    (np.nansum(matrix[ok], 1) / count[ok]).mean()
                    if ok.any()
                    else np.nan
                )

            risk = average(v)
            row = [risk]
            for i in range(3):
                g = average(v[:, group == i]) if (group == i).any() else np.nan
                row.append(g if np.isfinite(g) else risk)
            rr.append(row)
        studies_risks.append(np.array(rr))
    all_weights = weights(np.mean(studies_risks, 0))
    return (
        (all_weights[:, :1] + all_weights[:, 1:]) / 2,
        all_weights[:, 0],
        [weights(r)[:, 0] for r in studies_risks],
    )


def project(inputs):
    src = inputs["source"]
    old = inputs["original_source"]
    labs = ("Lawrence", "Guo")
    dev = [inputs["dev_" + s] for s in ("Shi", "NCI60", "CRC65")]
    history = []
    for lab in labs:
        q = inputs["original_" + lab]
        pred, group = robust_bank(old, q)
        truth = np.where(q["prior_mask"], q["prior_truth"], np.nan)
        sd = standardized(q["y"])[2]
        history.append(({k: abs(p - truth) / sd for k, p in pred.items()}, group))
    names = sorted(history[0][0])
    weights, pooled, local_w = historical_mixture(history, names)
    all_preds = {}
    for i, lab in enumerate(labs):
        q = inputs[lab]
        pred, group = robust_bank(src, q)
        base = fit(src, dev, q)
        np.testing.assert_allclose(
            base["direct_stack_pooled"], pred["square_12"], rtol=1e-6, atol=1e-5
        )
        stack = np.stack([pred[k] for k in names])
        composites = {
            NOMINEE: np.einsum("mng,mg->ng", stack, weights[:, group]),
            "pooled_cross_study_selection": np.einsum("mng,m->ng", stack, pooled),
            "study_specific_selection": np.einsum("mng,m->ng", stack, local_w[i]),
            "equal_robust": stack.mean(0),
        }
        for k, v in {**base, **pred, **composites}.items():
            all_preds[lab + "__" + k] = v.astype("f4")
    return all_preds


if __name__ == "__main__":
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
        inputs = {
            m.name.split(".")[0]: dict(
                np.load(io.BytesIO(archive.extractfile(m).read()))
            )
            for m in archive
            if m.isfile() and m.name.endswith(".npz") and not m.name.startswith(".")
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = project(inputs)
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    sys.stdout.buffer.write(b.getvalue())
