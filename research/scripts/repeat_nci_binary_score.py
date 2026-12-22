"""Score the same binary probability forecast on independent preparations at one center."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def score_probabilities(truth, forecasts, names, cells, drugs, dates, nominee, draws=16384, seed=9201):
    y = np.asarray(truth)
    v = np.asarray(forecasts, dtype=float)
    cells, drugs, dates = map(np.asarray, (cells, drugs, dates))
    if (y.ndim != 1 or not y.size or not np.isin(y, [0, 1]).all() or v.shape != (len(y), len(names))
            or not np.all((0 <= v) & (v <= 1)) or len(set(names)) != len(names)
            or any(z.shape != y.shape for z in (cells, drugs, dates))):
        raise ValueError("Invalid binary outcomes, probabilities or physical sampling units")
    j = names.index(nominee)
    lines, fi, counts = np.unique(cells, return_inverse=True, return_counts=True)
    drugs, di = np.unique(drugs, return_inverse=True)
    visits, ti = np.unique(dates, return_inverse=True)
    groups = [np.flatnonzero(fi == g) for g in range(len(lines))]
    weights = 1 / (len(lines) * counts[fi])
    losses = (v - y[:, None]) ** 2
    risk = weights @ losses
    rng = np.random.default_rng(seed)
    def multiplicities(n):
        return rng.multinomial(n, np.full(n, 1/n), draws)
    fw, dw, tw = map(multiplicities, (len(lines), len(drugs), len(visits)))
    simulated = np.zeros((draws, len(names)))
    totals = np.zeros(draws)
    for k, idx in enumerate(groups):
        frequency = dw[:, di[idx]] * tw[:, ti[idx]]
        mass = frequency.sum(1)
        simulated += (frequency @ losses[idx]) * (fw[:, k] / np.maximum(mass, 1))[:, None]
        totals += fw[:, k] * (mass > 0)
    valid = totals > 0
    simulated = simulated[valid] / totals[valid, None]
    gains = simulated - simulated[:, j, None]
    gain = risk - risk[j]
    alpha = .05 / (92 * 93)
    widths = np.stack([np.mean(2 * np.abs(v[idx] - v[idx, j, None]), axis=0) for idx in groups])
    lower = gain - np.sqrt(np.log(1 / alpha) / 2) * np.linalg.norm(widths, axis=0) / len(lines)
    intervals = np.quantile(gains, [.025, .975], axis=0).T.tolist()
    methods = {}
    both = len(np.unique(y)) == 2
    for i, method in enumerate(names):
        prob = v[:, i]
        positive = y == 1
        flagged = prob >= .5
        counts = {key: int(np.sum(u)) for key,u in {
            "tp": positive & flagged, "tn": ~positive & ~flagged,
            "fp": ~positive & flagged, "fn": positive & ~flagged,
        }.items()}
        events = weights[positive].sum()
        controls = weights[~positive].sum()
        # A prediction exactly equal to one belongs in the last fixed bin.
        index = np.minimum((5 * prob).astype(int), 4)
        reliability = []
        for b in range(5):
            use = index == b
            mass = weights[use].sum()
            reliability.append(dict(curves=int(use.sum()), cell_weight=float(mass),
                predicted=float(weights[use] @ prob[use] / mass) if mass else None,
                observed=float(weights[use] @ y[use] / mass) if mass else None))
        methods[method] = dict(brier=float(risk[i]), rank=1+int(np.sum(risk < risk[i])),
            brier_gain=float(gain[i]), crossed_gain_95=intervals[i], conditional_lower=float(lower[i]),
            mean_probability=float(weights @ prob), average_precision=float(average_precision_score(y,prob,sample_weight=weights)) if both else None,
            roc_auc=float(roc_auc_score(y,prob,sample_weight=weights)) if both else None, counts=counts,
            sensitivity=float(weights[positive & flagged].sum()/events) if events else None,
            specificity=float(weights[~positive & ~flagged].sum()/controls) if controls else None,
            precision=float(weights[positive & flagged].sum()/weights[flagged].sum()) if flagged.any() else None,
            reliability=reliability)
    sets = {
        "matched": [i for i,n in enumerate(names) if i != j and not n.startswith("all/")],
        "exact_pooled": [i for i,n in enumerate(names) if i != j and "/pooled/" in n and not n.startswith("all/")],
        "full_history": [i for i,n in enumerate(names) if n.startswith("all/")],
    }
    fields = {}
    for label, subset in sets.items():
        if not subset:
            continue
        best = min(risk[subset])
        fields[label] = dict(gain=float(best-risk[j]), best=[names[i] for i in subset if risk[i] == best],
            crossed_95=np.quantile(gains[:, subset].min(1), [.025, .975]).tolist(), conditional_lower=float(min(lower[subset])))
    omitted = {}
    for day in visits:
        retained = [g[dates[g] != day] for g in groups]
        remaining = [losses[g].mean(0) for g in retained if len(g)]
        if remaining:
            reduced = np.mean(remaining,axis=0)
            omitted[str(day)] = float(min(reduced[sets["matched"]])-reduced[j])
    return dict(curves=len(y), cell_lines=len(lines), compounds=len(drugs), plan_dates=len(visits), positives=int(y.sum()),
                weighted_prevalence=float(weights@y), nominee=nominee, draws=draws, valid_draws=int(valid.sum()),
                seed=seed, alpha=alpha, methods=methods, fields=fields, omitted_plan_date_gains=omitted)
