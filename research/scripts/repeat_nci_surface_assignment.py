"""Cell-line assignment control for eight off-center NCI combination wells."""

import numpy as np
import pandas as pd


def _pool(rows, y, pred):
    fields = ["first", "second", "line", "pair"]
    if not rows.columns.is_unique or not set(fields).issubset(rows.columns):
        raise ValueError("Incomplete grid roster")
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if (y.shape != (len(rows), 8) or pred.shape != y.shape
            or not np.isfinite(y).all() or not np.isfinite(pred).all()):
        raise ValueError("Expected eight finite observations and forecasts per grid")
    for row in rows[fields].itertuples(index=False):
        if (not all(isinstance(s, str) and s.strip() for s in row)
                or row.pair != "/".join(sorted((row.first, row.second)))):
            raise ValueError("Invalid line or unordered drug pair")

    # Transpose both surfaces before taking medians. Slot 4 of the 3x3 is absent.
    surfaces = np.stack((y, pred), axis=1)
    reverse = (rows["first"] > rows["second"]).to_numpy(dtype=bool)
    surfaces[reverse] = surfaces[reverse][:, :, [0, 3, 5, 1, 6, 2, 4, 7]]
    index = pd.MultiIndex.from_frame(rows[["pair", "line"]])
    pooled = pd.DataFrame(surfaces.reshape(len(rows), 16), index=index)
    pooled = pooled.groupby(level=["pair", "line"], sort=True).median().reset_index()
    pooled = pooled[pooled.groupby("pair").line.transform("size") > 1]
    if pooled.empty:
        raise ValueError("No drug pair has multiple distinct cell lines")
    return pooled.reset_index(drop=True)


def _intervals(pooled, gain, draws):
    """Cross pair and line counts, holding each line's comparison pool fixed."""
    pairs, i, sizes = np.unique(pooled.pair, return_inverse=True, return_counts=True)
    lines, j = np.unique(pooled.line, return_inverse=True)
    # Factor the usual crossed ratio into two small matrices per batch of draws.
    mass = np.zeros((len(pairs), len(lines)))
    scores = np.zeros_like(mass)
    mass[i, j] = 1 / sizes[i]
    scores[i, j] = gain / sizes[i]
    rng = np.random.default_rng(20261207)
    samples = []
    for start in range(0, draws, 40):
        n = min(40, draws - start)
        a = rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), size=n)
        b = rng.multinomial(len(lines), np.full(len(lines), 1 / len(lines)), size=n)
        total = ((a @ mass) * b).sum(1)
        numerator = ((a @ scores) * b).sum(1)
        valid = total > 0
        samples.append(numerator[valid] / total[valid])
    sampled = np.concatenate(samples)
    if not len(sampled):
        raise ValueError("No crossed draw retained a line and pair in common")
    limits = {"interval95": .025, "interval97_5": .0125, "interval99_375": .003125}
    return dict(valid_draws=len(sampled), **{
        name: np.quantile(sampled, [tail, 1-tail]).tolist() for name, tail in limits.items()
    })


def assignment(rows, y, pred, *, draws=32768, permutations=1000):
    """Score correct and random assignments, with equal weight per eligible drug pair."""
    if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (draws, permutations)):
        raise ValueError("Expected positive resampling counts")
    pooled = _pool(rows, y, pred)
    values = pooled.iloc[:, 2:].to_numpy()
    rng = np.random.default_rng(20261216234)
    shuffled = np.zeros(permutations)
    gain = np.empty(len(pooled))
    correct, expected = [], []
    for idx in pooled.groupby("pair", sort=True).indices.values():
        truth, predictions = np.split(values[idx], 2, axis=1)
        # A cost entry represents all eight wells, so one permutation moves a whole grid.
        cost = np.abs(truth[:, None, :] - predictions[None, :, :]).mean(axis=2)
        original, random = cost.diagonal(), cost.mean(axis=1)
        gain[idx] = random - original
        correct.append(original.mean())
        expected.append(random.mean())
        lines = np.arange(len(idx))
        order = rng.permuted(np.broadcast_to(lines, (permutations, len(idx))), axis=1)
        shuffled += cost[lines, order].mean(axis=1)
    score, baseline = float(np.mean(correct)), float(np.mean(expected))
    ties_or_better = np.count_nonzero(shuffled / len(correct) <= score + 1e-12)
    return dict(pairs=len(correct), lines=int(pooled.line.nunique()), cells_and_pairs=len(pooled),
                correct=score, random_expected_error=baseline, gain=baseline-score,
                permutation_p=(1+ties_or_better)/(1+int(permutations)),
                permutations=int(permutations), draws=int(draws), **_intervals(pooled, gain, draws))
