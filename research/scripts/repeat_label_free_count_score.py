"""Score the complete issued counting field while respecting actual acquisition groups."""

import collections
import itertools

import numpy as np


def evaluate(
    names,
    forecasts,
    observed,
    groups,
    nominee,
    draws=1000000,
    seed=470047,
    nominee_tests=1,
    family=47,
):
    estimates = np.asarray(forecasts, float)
    actual = np.asarray(observed, float)
    groups = np.asarray(groups)
    if (
        len(set(names)) != len(names)
        or nominee not in names
        or estimates.shape != (len(names), len(actual))
        or groups.shape != actual.shape
    ):
        raise ValueError("Forecast roster or receiving key dimensions differ")
    if (
        not np.isfinite(estimates).all()
        or not np.isfinite(actual).all()
        or np.any(estimates < 0)
        or np.any(actual < 0)
    ):
        raise ValueError("Counts must be nonnegative and finite")
    selected = names.index(nominee)
    rivals = np.array([i for i in range(len(names)) if i != selected])
    unique = np.unique(groups)
    err = np.abs(np.log2(1 + estimates) - np.log2(1 + actual))
    raw = np.abs(estimates - actual)
    per_group = np.asarray([err[:, groups == g].sum(1) for g in unique])
    sizes = np.array([(groups == g).sum() for g in unique])
    overall = per_group.sum(0) / len(actual)
    point = int(rivals[np.argmin(overall[rivals])])
    same = [
        names[i] for i in rivals if np.array_equal(estimates[selected], estimates[i])
    ]
    margins = []
    winners = collections.Counter()
    rng = np.random.default_rng(seed)
    ng = len(unique)
    if ng <= 5:
        weights = np.asarray(
            [
                np.bincount(seq, minlength=ng)
                for seq in itertools.product(range(ng), repeat=ng)
            ]
        )
        n_draw = len(weights)
        exact = n_draw
    else:
        weights = None
        n_draw = draws
        exact = None
    for begin in range(0, n_draw, 4096):
        block = (
            weights[begin : begin + 4096]
            if weights is not None
            else rng.multinomial(
                ng, np.full(ng, 1 / ng), size=min(n_draw - begin, 4096)
            )
        )
        loss = (block @ per_group) / (block @ sizes)[:, None]
        win = rivals[np.argmin(loss[:, rivals], axis=1)]
        margins.extend((loss[np.arange(len(loss)), win] - loss[:, selected]).tolist())
        winners.update(names[i] for i in win)
    if nominee_tests not in (1, 2):
        raise ValueError("Invalid count of prospective nominees")
    if not isinstance(family, int) or family < 1:
        raise ValueError("Invalid experiment family number")
    tail = 0.05 / (family * (family + 1) * 2 * nominee_tests)
    m = np.asarray(margins)
    lower = float(np.quantile(m, tail, method="lower"))
    ranks = sorted(range(len(names)), key=lambda i: (overall[i], names[i]))
    return {
        "nominee": nominee,
        "fields": len(actual),
        "physical_groups": list(map(str, unique)),
        "methods": len(names),
        "point_rank": int(np.count_nonzero(overall < overall[selected] - 1e-12) + 1),
        "point_margin": float(overall[point] - overall[selected]),
        "best_competitor": names[point],
        "identical": same,
        "adjusted_lower_margin": lower,
        "superior": bool(lower > 0 and not same),
        "draws": n_draw,
        "exact_ordered_draws": exact,
        "one_sided_tail": tail,
        "sign_test_finest_probability": 2.0 ** (-ng),
        "margin_distribution": {
            "minimum": float(m.min()),
            "q025": float(np.quantile(m, 0.025)),
            "median": float(np.median(m)),
            "q975": float(np.quantile(m, 0.975)),
            "maximum": float(m.max()),
        },
        "exact_margins": m.tolist() if exact is not None else None,
        "competitor_wins_by_draw": dict(winners),
        "ranked": [
            {
                "method": names[i],
                "log_mae": float(overall[i]),
                "count_mae": float(raw[i].mean()),
                "count_bias": float((estimates[i] - actual).mean()),
                "per_group_log_mae": dict(
                    zip(map(str, unique), (per_group[:, i] / sizes).tolist())
                ),
            }
            for i in ranks
        ],
    }
