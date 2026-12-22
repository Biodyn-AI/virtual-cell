"""Use independent dated batches for the primary and edge-inclusive JUMP count comparisons."""

from math import comb

import numpy as np


def exact_date_margins(names, values, truth, groups, nominee):
    """One-sided paired sign tests against all competitors, with exact handling of zero margins."""
    groups = np.asarray(groups)
    truth = np.asarray(truth)
    preds = np.asarray(values)
    if (
        preds.shape != (len(names), len(truth))
        or len(truth) != len(groups)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Forecasts, reference and acquisitions must align")
    err = np.abs(np.log2(1 + preds) - np.log2(1 + truth))
    unique = np.unique(groups)
    loss = np.array([err[:, groups == g].mean(1) for g in unique])
    selected = names.index(nominee)
    summaries = {}
    for i, k in enumerate(names):
        if i == selected:
            continue
        margin = loss[:, i] - loss[:, selected]
        wins = int(np.sum(margin > 1e-12))
        losses = int(np.sum(margin < -1e-12))
        n = wins + losses
        p = sum(comb(n, j) for j in range(wins, n + 1)) / 2**n if n else 1.0
        summaries[k] = {
            "improved_dates": wins,
            "worse_dates": losses,
            "tied_dates": len(unique) - n,
            "exact_p": p,
            "date_margins": dict(zip(map(str, unique), margin.tolist(), strict=True)),
        }
    return {
        "rivals": summaries,
        "all_other_models_maximum_exact_p": max(
            v["exact_p"] for v in summaries.values()
        ),
        "dates": len(unique),
        "smallest_possible_one_sided_p": 2 ** (-len(unique)),
    }
