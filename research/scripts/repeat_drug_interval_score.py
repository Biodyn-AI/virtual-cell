"""Family-balanced scores and uncertainty for registered drug-response interval forecasts."""

import numpy as np

from repeat_drug_interval_design import score_difference_bounds
from repeat_drug_predictive_width import interval_score


def score_site(y, quantiles, names, nominee, families, drugs, draws=16384, seed=7801, alpha=.05 / (78 * 79)):
    y = np.asarray(y, float)
    values = np.asarray(quantiles, float)
    index = names.index(nominee)
    if values.shape != (len(y), len(names), 5) or not len(y) or len(set(names)) != len(names):
        raise ValueError("Unmatched forecast bank")
    family_ids, fi = np.unique(families, return_inverse=True)
    chem, ci = np.unique(drugs, return_inverse=True)
    unit_count = len(family_ids)
    loss = np.column_stack([interval_score(y, values[:, j],) for j in range(len(names))])
    row_groups = [np.flatnonzero(fi == j) for j in range(unit_count)]

    def family_table(rows):
        return np.stack([rows[group].mean(axis=0) for group in row_groups])

    by_family = family_table(loss)
    avg = by_family.mean(axis=0)
    rng = np.random.default_rng(seed)
    fw = rng.multinomial(unit_count, np.full(unit_count, 1 / unit_count), draws)
    cw = rng.multinomial(len(chem), np.full(len(chem), 1 / len(chem)), draws)
    family_boot = fw @ by_family / unit_count
    crossed = np.zeros((draws, len(names)))
    total = np.zeros(draws)
    for i, rows in enumerate(row_groups):
        weights = cw[:, ci[rows]]
        mass = weights.sum(axis=1)
        crossed += (weights @ loss[rows]) * (fw[:, i] / np.maximum(mass, 1))[:, None]
        total += fw[:, i] * (mass > 0)
    valid = total > 0
    crossed = crossed[valid] / total[valid, None]
    fb = family_boot - family_boot[:, [index]]
    cb = crossed - crossed[:, [index]]
    opponents = np.arange(len(names)) != index
    adjusted_lower = {}
    for j, name in enumerate(names):
        lo, hi = score_difference_bounds(values[:, j], values[:, index])
        width = family_table(hi - lo)
        adjusted_lower[name] = float(avg[j] - avg[index] - np.linalg.norm(width) * np.sqrt(np.log(1 / alpha) / 2) / unit_count)
    metrics = {"median_mae": np.abs(values[:, :, 2] - y[:, None])}
    for lo, hi, label in ((0, 4, "90"), (1, 3, "50")):
        metrics["width" + label] = values[:, :, hi] - values[:, :, lo]
        metrics["coverage" + label] = (values[:, :, lo] <= y[:, None]) & (y[:, None] <= values[:, :, hi])
    averages = {key: family_table(matrix).mean(axis=0) for key, matrix in metrics.items()}
    fci, cci = [np.quantile(mat, [.025, .975], axis=0).T.tolist() for mat in (fb, cb)]
    intervals = np.quantile(crossed, [.025, .975], axis=0).T.tolist()
    methods = {name: {"rank": 1 + int((avg < avg[j]).sum()), "wis": float(avg[j]),
                      "gain_over_nominee": float(avg[j] - avg[index]), "family_lower": adjusted_lower[name],
                      "family_gain_95": fci[j], "crossed_gain_95": cci[j], "crossed_wis_95": intervals[j],
                      **{k: float(v[j]) for k, v in averages.items()}}
               for j, name in enumerate(names)}
    best = avg[opponents].min()
    return {"families": unit_count, "chemistries": len(chem), "curves": len(y), "draws": draws, "seed": seed,
            "crossed_draws": int(valid.sum()), "family_alpha": alpha, "methods": methods,
            "reselected": {"observed_gain": float(best - avg[index]),
                "strongest_competitors": [n for j, n in enumerate(names) if opponents[j] and avg[j] == best],
                "family_95": np.quantile(fb[:, opponents].min(1), [.025, .975]).tolist(),
                "crossed_95": np.quantile(cb[:, opponents].min(1), [.025, .975]).tolist(),
                "family_intersection_union_lower": min(adjusted_lower[n] for n in names if n != nominee)}}
