"""Estimate which morphology regressions transfer to ordinary and strongly perturbed cells."""

import numpy as np
from scipy.optimize import minimize
from repeat_painting import standard


def gates(reference, values, knots):
    """Interpolate among neighboring percentile groups without seeing held outcomes."""
    cuts = np.quantile(reference, knots)
    # Repeated cut values occur for a constant sensor. A single group then
    # supplies the pooled prediction in both calibration and deployment.
    cuts = np.unique(cuts)
    columns = np.eye(len(cuts))
    return np.column_stack([np.interp(values, cuts, column) for column in columns])


def conditional_weights(experts, target, membership):
    """Fit convex expert weights for each region, with a small pooled-sample prior."""
    weights = []
    count = experts.shape[1]
    uniform = np.full(count, 1 / count)
    for assigned in membership.T:
        sample = assigned + 24 / len(assigned)
        sample = sample / sample.sum()

        def objective(coef):
            residual = experts @ coef - target
            smooth = np.sqrt(residual * residual + 0.0001)
            return (
                sample @ smooth + 0.001 * (coef @ coef),
                experts.T @ (sample * residual / smooth) + 0.002 * coef,
            )

        sol = minimize(
            objective,
            uniform,
            jac=True,
            method="SLSQP",
            bounds=[(0, 1)] * count,
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda w: w.sum() - 1,
                    "jac": lambda w: np.ones_like(w),
                }
            ],
            options={"maxiter": 300, "ftol": 1e-9},
        )
        if not sol.success:
            raise ValueError(f"Conditional weights failed: {sol.message}")
        positive = sol.x.clip(0)
        weights.append(positive / positive.sum())
    return np.stack(weights)


def predict_regimes(experts, membership, weights):
    return np.sum(experts * (membership @ weights), axis=1)


def concentration(body, nuclei, fit):
    dc, ds = standard(body[fit])
    nc, ns = standard(nuclei[fit])
    donor = (body - dc) / ds
    nuclear = (nuclei - nc) / ns
    # Use robust magnitudes for both spheres. Dissimilar paired nuclei tell us
    # when donor calibration may fail despite an accurate receiving measurement.
    size = np.maximum(np.log1p(abs(donor)).mean(1), np.log1p(abs(nuclear)).mean(1))
    disagreement = np.log1p(abs(nuclear - donor[:, 8:16])).mean(1)
    return size, disagreement


def family_predictions(oof, issued, target):
    """Keep distinct regression families to limit variance in the smallest response group."""
    groups = {}
    for key in oof:
        prefix = next(
            (
                p
                for p in (
                    "robust_hierarchical_",
                    "hierarchical_linear_",
                    "hierarchical_rbf_",
                    "kernel_rbf_",
                    "kernel_laplace_",
                    "local_only_",
                    "cca_",
                    "rrr_",
                    "nucleus_only_",
                    "ridge_",
                )
                if key.startswith(p)
            ),
            key,
        )
        groups.setdefault(prefix, []).append(key)
    score = {k: np.mean(abs(v - target), 0) for k, v in oof.items()}
    a, b = [], []
    for names in groups.values():
        best = [
            min(names, key=lambda k: float(score[k][j])) for j in range(target.shape[1])
        ]
        a.append(np.column_stack([oof[k][:, j] for j, k in enumerate(best)]))
        b.append(np.column_stack([issued[k][:, j] for j, k in enumerate(best)]))
    return np.stack(a, 1), np.stack(b, 1)


def conditioned(oof, issued, body, nuclei, xy, plates, cal, held, y, folds):
    from repeat_painting_spatial import local_outputs

    train, test = family_predictions(oof, issued, y[cal])
    size, distance = concentration(body, nuclei, cal)
    strength = gates(size[cal], size, (0.25, 0.74, 0.98))
    conflict = gates(distance[cal], distance, (0.35, 0.90))
    both = (strength[:, :, None] * conflict[:, None, :]).reshape(len(size), -1)
    outputs = {}
    for label, membership in (
        ("pooled", np.ones((len(size), 1))),
        ("strength", strength),
        ("disagreement", conflict),
        ("joint", both),
    ):
        anchor_estimates = np.empty_like(y[cal])
        held_estimates = np.empty_like(y[held])
        for j in range(y.shape[1]):
            truth = y[cal, j]
            al = membership[cal]
            a, b = train[:, :, j], test[:, :, j]
            w = conditional_weights(a, truth, al)
            held_estimates[:, j] = predict_regimes(b, membership[held], w)
            # Cross-fit gating weights as well as the component predictors before
            # estimating how the remaining error varies over the culture plate.
            for fold in np.unique(folds):
                valid = folds == fold
                wf = conditional_weights(a[~valid], truth[~valid], al[~valid])
                anchor_estimates[valid, j] = predict_regimes(a[valid], al[valid], wf)
        outputs[label + "_uncorrected"] = held_estimates
        outputs[label + "_spatial"] = local_outputs(
            anchor_estimates,
            held_estimates,
            y[cal],
            xy[cal],
            plates[cal],
            xy[held],
            plates[held],
            folds,
        )["spatial_stack"]
    return outputs
