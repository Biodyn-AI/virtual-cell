"""Double-precision replay of the NCI surface primary comparison."""

import numpy as np
import pandas as pd

import repeat_matrix_score


def _difference(expected, reported, name, atol, rtol=0.):
    observed = np.asarray(reported, dtype=float)
    if (observed.shape != np.shape(expected) or not np.isfinite(observed).all()
            or not np.allclose(expected, observed, atol=atol, rtol=rtol)):
        raise ValueError(f"Incorrect {name}")
    return float(np.max(np.abs(expected - observed)))


def _limits(sample, record, atol):
    return max(_difference(np.percentile(sample, [tail, 100-tail]), record.get(name),
                           name, atol, rtol=6e-6)
               for name, tail in (("interval95", 2.5), ("interval97_5", 1.25),
                                  ("interval99_375", .3125)))


def _weights(roster, attempts):
    # Match the registered draw order but apply the pair denominator after
    # combining the three integer multiplicities, retaining float64 throughout.
    rng = np.random.default_rng(20261207)
    factors = [pd.factorize(roster[key], sort=True) for key in ("pair", "line", "date")]
    pair = factors[0][0]
    sizes = np.bincount(pair)[pair]
    for start in range(0, attempts, 40):
        counts = np.ones((min(40, attempts-start), len(roster)), dtype=np.int64)
        for code, levels in factors:
            k = len(levels)
            counts *= rng.multinomial(k, [1/k]*k, size=len(counts))[:, code]
        weights = counts / sizes
        total = weights.sum(axis=1)
        valid = total > 0
        yield weights[valid] / total[valid, None]


def check(rows, errors, labels, comparison):
    """Replay the point, all fixed-winner draws and one full-field batch."""
    attempts = 32768
    errors = np.asarray(errors, dtype=float)
    if (not len(rows) or len(labels) < 2 or len(set(labels)) != len(labels)
            or errors.shape != (len(rows), len(labels)) or not np.isfinite(errors).all()
            or (errors < 0).any() or rows[["pair", "line", "date"]].isna().any().any()):
        raise ValueError("Invalid grid errors or clusters")
    if (comparison["equal_wells"] or comparison["attempted_draws"] != attempts
            or comparison["rows"] != len(rows) or comparison["pairs"] != rows.pair.nunique()
            or comparison["lines"] != rows.line.nunique() or comparison["dates"] != rows.date.nunique()
            or set(comparison["fixed"]) != set(labels[:-1])):
        raise ValueError("Unexpected primary comparison")

    point = np.mean([errors[idx].mean(0) for idx in rows.groupby("pair").indices.values()], axis=0)
    best = int(point[:-1].argmin())
    winner = labels[best]
    fixed = comparison["fixed"][winner]
    gain = point[best] - point[-1]
    expected = dict(loss=point[-1], rival_loss=point[best], gain=gain)
    if point[best] > 0:
        expected["percent"] = 100*gain/point[best]
    deltas = []
    for record, cols in [(comparison["field"], point[:-1]), (fixed, point[[best]])]:
        if (record["nominee"] != labels[-1] or record["winner"] != winner
                or record["competitors"] != len(cols)
                or record["rank"] != 1 + np.count_nonzero(cols < point[-1])
                or (not point[best] and record["percent"] is not None)):
            raise ValueError("Incorrect point winner or rank")
        for key, value in expected.items():
            deltas.append(_difference(value, record.get(key), key, 1e-10, 1e-11))

    chosen = errors[:, [best, -1]]
    samples = []
    for batch, weights in enumerate(_weights(rows, attempts)):
        samples.append(weights @ chosen)
        if batch == 0:
            full = weights @ errors
            original = repeat_matrix_score.draw_scores(
                errors.astype(np.float32), rows.pair.to_numpy(),
                [rows.line.to_numpy(), rows.date.to_numpy()], 40)
            if not len(full):
                raise ValueError("No valid full-field draws")
            loss_diff = _difference(full, original, "first batch losses", 1e-6, 6e-6)
            reselected = full[:, :-1].min(1) - full[:, -1]
            margin_diff = _difference(reselected, original[:, :-1].min(1) - original[:, -1],
                                      "reselected margins", 1e-4, 6e-6)

    rival, candidate = np.concatenate(samples).T
    if len(rival) != comparison["draws"]:
        raise ValueError("Incorrect valid draw count")
    # The original matrix product uses float32, including subtraction of two
    # nearly equal losses. Allow small absolute errors in the resulting margins.
    gains = rival - candidate
    gain_diff = _limits(gains, fixed, 1e-4)
    percent = fixed["percent_uncertainty"]
    if (percent is None) != (rival.min() == 0):
        raise ValueError("Incorrect percentage availability")
    pct_diff = None if percent is None else _limits(100*gains/rival, percent, 6e-4)
    return dict(fixed_winner=winner, attempted_draws=attempts, valid_draws=len(rival),
                first_batch_valid=len(full), max_point_diff=max(deltas),
                max_gain_interval_diff=gain_diff, max_percent_interval_diff=pct_diff,
                max_first_batch_loss_diff=loss_diff, max_reselected_gain_diff=margin_diff)
