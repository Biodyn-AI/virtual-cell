"""Predict labeled mature RNA after washout from the earlier two-pool measurements."""

import numpy as np

HALF_LIVES = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
CAPS = (5, 20, 80, 320)
WIDTHS = (0, 1, 2)
NOMINEE = "native/calibrated_two_pool"


def chase(u0, s0, beta, gamma, time, coupled=True):
    """Analytic labeled fractions with constant pool sizes and first-order transfer."""
    pre = np.exp(-beta * time)
    mature = np.exp(-gamma * time)
    difference = np.asarray(gamma - beta)
    feed = np.divide(
        pre - mature, difference, out=np.zeros_like(pre + mature), where=difference != 0
    )
    # This continuous limit avoids a singularity when the two rate constants match.
    feed = np.where(difference == 0, time * mature, feed) * gamma
    return u0 * pre, s0 * mature + (u0 * feed if coupled else 0)


def fractions(counts):
    sl, su, ul, uu = np.asarray(counts, float).T
    return (ul + 0.5) / (ul + uu + 1), (sl + 0.5) / (sl + su + 1)


def rate_forecast(counts, cap, width, coupled, maximum=False):
    counts = np.asarray(counts, float)
    if (
        counts.ndim != 2
        or counts.shape[1] != 8
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
    ):
        raise ValueError("Both pools require nonnegative earlier counts")
    # Limit the resident array size on the shared Linux worker. Each likelihood
    # concerns one gene so the calculation has no cross-batch dependency.
    if len(counts) > 768:
        return np.concatenate(
            [
                rate_forecast(counts[i : i + 768], cap, width, coupled, maximum)
                for i in range(0, len(counts), 768)
            ]
        )
    hu, hs = np.meshgrid(HALF_LIVES, HALF_LIVES, indexing="ij")
    hu, hs = hu.ravel(), hs.ravel()
    b, g = np.log(2) / hu, np.log(2) / hs
    u0, s0 = fractions(counts[:, :4])
    u2, s2 = chase(u0[:, None], s0[:, None], b, g, 2, coupled)
    _, future = chase(u0[:, None], s0[:, None], b, g, 4, coupled)
    log_weight = np.zeros_like(future)
    if width:
        log_weight -= ((np.log2(hu) - 1) ** 2 + (np.log2(hs) - 2) ** 2) / (2 * width**2)
    for prediction, positive, negative in (
        (s2, counts[:, 4], counts[:, 5]),
        (u2, counts[:, 6], counts[:, 7]),
    ):
        # With no precursor UMIs its likelihood has weight zero. Retain the
        # registered half-count initial estimate and the physical rate prior.
        n = positive + negative
        shrink = np.minimum(1, cap / np.maximum(n, 1))
        p = np.clip(prediction, 1e-12, 1 - 1e-12)
        log_weight += shrink[:, None] * (
            positive[:, None] * np.log(p) + negative[:, None] * np.log1p(-p)
        )
    if maximum:
        return future[np.arange(len(counts)), log_weight.argmax(axis=1)]
    order = np.argsort(future, axis=1, kind="stable")
    weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
    weight = np.take_along_axis(weight, order, axis=1)
    index = (np.cumsum(weight, axis=1) < 0.5 * weight.sum(axis=1, keepdims=True)).sum(
        axis=1
    )
    return future[np.arange(len(counts)), order[np.arange(len(counts)), index]]


def physics_bank(train, truth, sites, query):
    out = {}
    selection = {}
    for coupled in (True, False):
        label = "two_pool" if coupled else "single_pool"
        trials = {}
        for cap in CAPS:
            for width in WIDTHS:
                pred = rate_forecast(train, cap, width, coupled)
                trials[cap, width] = float(
                    np.mean(
                        [
                            np.mean(np.abs(pred[sites == s] - truth[sites == s]))
                            for s in np.unique(sites)
                        ]
                    )
                )
                out[f"physics/{label}_cap{cap}_prior{width}"] = rate_forecast(
                    query, cap, width, coupled
                )
        cap, width = min(trials, key=trials.get)
        out["native/calibrated_" + label] = out[
            f"physics/{label}_cap{cap}_prior{width}"
        ].copy()
        out["physics/maximum_likelihood_" + label] = rate_forecast(
            query, np.inf, 0, coupled, True
        )
        selection[label] = {
            "cap": cap,
            "width": width,
            "calibration_mae": {f"{c}/{w}": v for (c, w), v in trials.items()},
        }
    # The ablation uses the exact parameters chosen for the two-pool nominee.
    c, w = selection["two_pool"]["cap"], selection["two_pool"]["width"]
    out["native/without_precursor_flow"] = out[
        f"physics/single_pool_cap{c}_prior{w}"
    ].copy()
    return out, selection


def features(counts, sites):
    counts = np.asarray(counts, float)
    u0, s0 = fractions(counts[:, :4])
    u2, s2 = fractions(counts[:, 4:])
    single = np.clip(s2 * s2 / s0, 0, 1)
    x = np.column_stack(
        [
            np.log1p(counts),
            u0,
            s0,
            u2,
            s2,
            u2 - u0,
            s2 - s0,
            u2 - s2,
            single,
            np.asarray(sites) == "Utrecht",
        ]
    )
    return x, single
