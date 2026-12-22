"""Transfer a labeled-RNA forecast using the mature counts available in bulk assays."""

import numpy as np

from repeat_rna_splicing_issue import boosted_estimators, conventional_estimators
from repeat_rna_zero_calibration import rank_features

NOMINEE = "rank/fractional/equal_blend"


def observations(counts, centered, rates):
    """Build the same early features for a new assay and historical training assays."""
    from repeat_rna_joint_rate import joint_anchor

    counts = np.asarray(counts)
    centered, rates = np.asarray(centered), np.asarray(rates)
    if counts.ndim != 2 or counts.shape[1] != 4 or min(counts.shape) == 0:
        raise ValueError("Expected labeled and total read counts at both clocks")
    if centered.shape != (len(counts),) or rates.shape != centered.shape:
        raise ValueError("Historical rates do not align with early counts")
    a, n, b, m = counts.T
    if (not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1).any()
            or (a > n).any() or (b > m).any() or not np.isfinite(centered).all()
            or not np.isfinite(rates).all() or (rates <= 0).any()):
        raise ValueError("Invalid measured counts or external rate")
    p0, p2 = (a + .5) / (n + 1), (b + .5) / (m + 1)
    loss = np.log(p0 / p2)
    qualified = (n >= 20) & (m >= 20)
    if not qualified.any():
        raise ValueError("No genes meet the early depth requirement")
    typical = max(0., np.median(loss[qualified]))
    # The common anchor reads only labeled and unlabeled mature counts in this layout.
    mature = np.zeros((len(a), 8))
    mature[:, [0, 1, 4, 5]] = np.column_stack([a, n - a, b, m - b])
    raw = {
        "persistence": p2, "exponential": np.clip(p2**2 / p0, 0, 1),
        "population": p2 * np.exp(-typical), "published": p2 * np.exp(-2 * rates),
        "joint": joint_anchor(mature, centered, typical, .12, .5, True),
        "no_identity": joint_anchor(mature, centered, typical, .12, 0., True),
    }
    columns = np.column_stack([np.log1p(n), np.log1p(m), p0, p2, loss,
                               centered, np.log(rates), *raw.values()])
    return columns, raw


def transfer_target(mode, anchor, fraction):
    if mode == "direct":
        return np.zeros_like(anchor), np.ones_like(anchor)
    if mode == "additive":
        return anchor, np.ones_like(anchor)
    if mode == "fractional":
        return anchor, np.maximum(fraction, .02)
    raise ValueError("Unknown response scale")


def predict_transfer(fit_x, query_x, y, fit_anchor, query_anchor, fit_fraction,
                     query_fraction, schema, kind, maximum=1.):
    if schema == "rank":
        # Each laboratory contributes its own empirical feature distribution.
        fit_x, query_x = rank_features(fit_x, fit_x), rank_features(query_x, query_x)
    elif schema != "absolute":
        raise ValueError("Unknown feature scale")
    if kind not in ("conventional", "boosted"):
        raise ValueError("Unknown competitor roster")
    predictions = {}
    for mode in ("direct", "additive", "fractional"):
        offset, scale = transfer_target(mode, fit_anchor, fit_fraction)
        future, future_scale = transfer_target(mode, query_anchor, query_fraction)
        target = (y - offset) / scale
        if mode == "fractional":
            target = np.clip(target, -1, 1)
        models = conventional_estimators(len(y)) if kind == "conventional" else boosted_estimators()
        prefix = f"{schema}/{mode}/"
        for name, model in models.items():
            residual = model.fit(fit_x, target).predict(query_x)
            predictions[prefix + name] = np.clip(future + future_scale * residual, 0, maximum)
        if kind == "conventional":
            predictions[prefix + "equal_blend"] = (
                predictions[prefix + "extra_trees"] + predictions[prefix + "hist_absolute_error"]
            ) / 2
    return predictions
