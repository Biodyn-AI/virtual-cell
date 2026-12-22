"""Citrate composition from two precursor profiles, optionally with a measured total."""
from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor

from scripts import citrate1117 as prior
from scripts.citrate1117 import previous, digest_arrays
from scripts.citrate1117_audit import optimal


def precursors(x, instrument):
    a, b = x[:, :4].copy(), x[:, 4:9].copy()
    ra, rb, rc = prior.INSTRUMENT
    active = (instrument & (a[:, 1] * ra[0, 0] > .75 * ra[1, 0] * a[:, 0])
              & (b[:, 1] * rb[0, 0] > .75 * rb[1, 0] * b[:, 0]))
    if x.shape[1] == 10:
        active &= x[:, 9] >= 1 - rc[0, 0] / rc[:, 0].sum()
    for i in np.flatnonzero(active):
        a[i] = prior.deconvolve(ra, a[i])
        b[i] = prior.deconvolve(rb, b[i])
    return previous.precursor(a)[:, 1:], b[:, 1:], active


def combine(a, b, active):
    left = np.column_stack([np.maximum(0., 1 - a.sum(1)), a])
    right = np.column_stack([np.maximum(0., 1 - b.sum(1)), b])
    out = np.zeros((len(a), 7))
    for k in range(3):
        out[:, k:k + 5] += left[:, [k]] * right
    out[active] = out[active] @ prior.INSTRUMENT[2].T
    return out / out.sum(1, keepdims=True)


def dilute(x, alpha, instrument=False):
    if x.ndim != 2 or x.shape[1] != 9 or not (0 <= alpha <= 1):
        raise ValueError("Supply nine precursor fractions and a dilution in [0,1]")
    a, b, active = precursors(x, instrument)
    return combine(a * alpha, b, active)


def anchor(x, instrument=False, weight=.5, addition=.5, factor=np.sqrt(8.)):
    """Estimate both component occupancies using the zero and positive mass constraints."""
    if x.ndim != 2 or x.shape[1] != 10:
        raise ValueError("Supply two precursor profiles and citrate positive mass")
    a, b, active = precursors(x, instrument)
    m = x[:, 9]
    a[:, 1] += addition * m
    a[(a.sum(1) + b.sum(1)) < 1e-12, 1] = 1.
    u, v = a.sum(1), b.sum(1) * factor
    left = a / np.maximum(u, 1e-30)[:, None]
    left[u == 0, 1] = 1.
    right = b / np.maximum(b.sum(1), 1e-30)[:, None]

    def solve(mass):
        s = 2 * mass / (u + v + np.sqrt((u - v)**2 + 4 * u * v * (1 - mass)))
        q = weight * np.minimum(b.sum(1), mass) + (1 - weight) * np.minimum(v * s, mass)
        p = np.divide(mass - q, 1 - q, out=np.zeros_like(q), where=q < 1)
        return combine(left * p[:, None], right * q[:, None], active)

    if not active.any():
        return solve(m)[:, 1:]
    # The instrument response changes the measured zero bin and truncates the upper tail.
    lo, hi = np.zeros_like(m), np.ones_like(m)
    for _ in range(52):
        mid = (lo + hi) / 2
        under = solve(mid)[:, 0] > 1 - m
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    return solve(np.where(active, hi, m))[:, 1:]


def training(blocks, holdout):
    labs = sorted({row[0] for row in blocks} - {holdout})
    entries = []
    for lab in labs:
        selected = [block for block in blocks if block[0] == lab]
        for _, _, x, y, groups in selected:
            w = prior.study_weights(groups) / (len(labs) * len(selected))
            entries.append((x, y, w, np.full(len(w), lab == "McGill")))
    return tuple(np.concatenate(items) for items in zip(*entries))


def fit(blocks, holdout):
    x, y, w, active = training(blocks, holdout)
    ratios = [2. ** (i / 8) for i in sorted(range(-24, 25), key=abs)]
    ratio = min(ratios, key=lambda r: w @ abs(prior.mechanism(x, r, active)[0] - y).sum(1))
    # With a fixed four-carbon pool mass, dilution changes the direct profile monotonically.
    grid = np.linspace(0, 1, 101)
    a, b, use = precursors(x[:, :9], active)
    masses = np.array([1 - combine(a * k, b, use)[:, 0] for k in grid])
    alpha = grid[np.argmin(abs(masses - x[:, 9]) @ w)]
    features = np.sqrt(x[:, :9] / 2)
    truth = np.column_stack([1 - x[:, 9], y])
    center = w @ truth
    residual = truth - dilute(x[:, :9], alpha, active)
    gram = cdist(features, features, "sqeuclidean")
    kernels = {h: np.linalg.solve(np.exp(-gram/h) + np.diag(.02/w), np.c_[truth-center, residual])
               for h in (.04, .4)}
    linear = np.linalg.solve(features.T @ (w[:, None] * features) + .001*np.eye(9),
                             features.T @ (w[:, None] * (truth-center)))
    trees = ExtraTreesRegressor(n_estimators=256, min_samples_leaf=2, random_state=1130, n_jobs=1)
    trees.fit(features, truth, sample_weight=w)
    free = features, kernels, linear, trees, truth, center
    culture = previous.train(x, y, w)
    stamp = dict(rows=len(w), source=digest_arrays([x, y, w, active]), ratio=ratio, alpha=alpha,
                 free=prior.fitted_digest(free), conditional=prior.fitted_digest(culture))
    return stamp, free, culture


def project(a):
    ordered = np.sort(a, axis=1)[:, ::-1]
    threshold = ((ordered.cumsum(1) - 1) / np.arange(1, 8)).max(1)
    return np.maximum(a - threshold[:, None], 0.)


def precursor_bank(x, fit, instrument):
    stamp, (features, kernels, linear, trees, truth, center), _ = fit
    direct = dilute(x, stamp["alpha"], instrument)
    query = np.column_stack([x, direct[:, 1:].sum(1)])
    f = np.sqrt(x / 2)
    distances = cdist(f, features, "sqeuclidean")
    updates = np.mean([np.exp(-distances/h) @ coeff for h, coeff in kernels.items()], axis=0)
    bank = dict(new=np.column_stack([direct[:, 0], anchor(query, instrument)]),
                diluted=direct, undiluted=dilute(x, 1., instrument),
                constrained=np.column_stack([direct[:, 0], prior.mechanism(query, 1., instrument)[0]]),
                refit1117=np.column_stack([direct[:, 0], prior.mechanism(query, stamp["ratio"], instrument)[0]]),
                mean=np.broadcast_to(center, direct.shape),
                nearest=truth[np.argsort(distances, axis=1)[:, :5]].mean(1),
                linear=project(center + f @ linear), trees=trees.predict(f),
                kernel=project(center + updates[:, :7]), residual=project(direct + updates[:, 7:]),
                zero=np.broadcast_to(np.eye(7)[0], direct.shape))
    validate(bank, np.ones(len(x)))
    return bank


def conditional_bank(x, fit, tissue, lab):
    stamp, _, culture = fit
    instrument = lab == "McGill"
    bank = dict(new=anchor(x, instrument), no_anchor=anchor(x, instrument, weight=0.),
                no_addition=anchor(x, instrument, addition=0.), no_scale=anchor(x, instrument, factor=1.),
                refit1117=prior.mechanism(x, stamp["ratio"], instrument)[0],
                mass_only=x[:, [-1]] * np.eye(6)[1], **previous.apply(tissue, x))
    if lab not in ("Kentucky", "Wistar"):
        bank["frozen1117"] = prior.mechanism(x, 2.**.75, instrument)[0]
    if instrument:
        bank["no_instrument"] = anchor(x)
        bank["instrument_only"] = prior.mechanism(x, 1., True, True)[0]
    bank.update({"culture_" + k: v for k, v in previous.apply(culture, x).items()
                 if k not in ("uniform", "plain", "constrained")})
    validate(bank, x[:, 9])
    return bank


def validate(bank, total):
    for pred in bank.values():
        np.testing.assert_allclose(pred.sum(1), total, rtol=0., atol=1e-11)
        if not np.all(np.isfinite(pred) & (pred >= -1e-12)):
            raise ValueError("Invalid prediction")


def evaluate(bank, truth, weights, strata):
    """Hindsight pair weights minimize weighted absolute error exactly for each pair."""
    controls = list(bank)[1:]

    def compare(w):
        def loss(pred):
            return w @ abs(pred-truth).sum(1) / 2
        singles = {name: loss(values) for name, values in bank.items()}
        best = min(controls, key=singles.get)
        best_loss, pair = singles[best], [best, best, 1.]
        keep = w > 0
        for a, b in combinations(controls, 2):
            t = optimal(bank[a][keep], bank[b][keep], truth[keep], w[keep])
            trial = loss(bank[b] + t * (bank[a] - bank[b]))
            if trial < best_loss:
                pair, best_loss = [a, b, t], trial
        gain = 1 - singles["new"]/best_loss if best_loss > 0 else None
        return dict(loss=singles, best=best, pair=pair, pair_loss=best_loss, gain=gain)

    report = compare(weights)
    omissions = []
    for key in np.unique(strata):
        keep = weights * (strata != key)
        if keep.sum() > 0:
            omissions.append(compare(keep / keep.sum())["gain"])
    report.update(deletions=len(omissions), min_gain=min(omissions) if omissions and None not in omissions else None)
    if truth.shape[1] == 7:
        report["mass_mae"] = {name: weights @ abs(truth[:, 0] - pred[:, 0]) for name, pred in bank.items()}
    return report
