"""Detect and rank later three-dose curves with native growth below time zero."""

import numpy as np


def curve_minimum(curves, cells, observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    cells = np.asarray(cells)
    curves = np.asarray(curves)
    if (observed.ndim != 1 or predicted.ndim != 2 or not observed.size
            or observed.shape != cells.shape or observed.shape != curves.shape
            or len(predicted) != len(observed) or not np.isfinite(observed).all()
            or not np.isfinite(predicted).all()):
        raise ValueError("Expected finite complete dose-level counts and forecasts")
    order = np.argsort(curves, kind="stable")
    _, sizes = np.unique(curves[order], return_counts=True)
    group_cells = cells[order].reshape(-1, 3) if np.all(sizes == 3) else None
    if group_cells is None or not np.all(group_cells == group_cells[:, :1]):
        raise ValueError("Every physical curve must have three doses from one cell line")
    return (group_cells[:, 0], observed[order].reshape(-1, 3).min(axis=1),
            predicted[order].reshape(-1, 3, predicted.shape[1]).min(axis=1))


def _ratio(numerator, denominator):
    out = np.full(np.shape(numerator), np.nan, dtype=float)
    return np.divide(numerator, denominator, out=out, where=denominator > 0)


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _interval(values):
    valid = values[np.isfinite(values)]
    return np.quantile(valid, [.025, .975]).tolist() if len(valid) else None


def _weighted_ap(weights, positive, risk, valid):
    # Treat a tied score as one decision threshold, including when every score ties.
    order = np.argsort(-risk, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(risk[order]) != 0), len(risk) - 1]
    answer = np.full(len(weights), np.nan)
    for start in range(0, len(weights), 64):
        batch = weights[start:start + 64, order]
        tp = np.cumsum(batch * positive[order], axis=1)[:, last]
        total = np.cumsum(batch, axis=1)[:, last]
        precision = np.nan_to_num(_ratio(tp, total))
        increments = np.diff(tp, axis=1, prepend=0.)
        answer[start:start + len(batch)] = _ratio((increments * precision).sum(1), tp[:, -1])
    return np.where(valid, answer, np.nan)


def net_loss_scores(cells, growth, forecasts, names, nominee, draws=1024, seed=83084):
    """Score one laboratory, equally weighting each cell line in the observed cohort."""
    growth = np.asarray(growth, dtype=float)
    forecasts = np.asarray(forecasts, dtype=float)
    cells = np.asarray(cells)
    if (not growth.size or growth.ndim != 1 or cells.shape != growth.shape
            or forecasts.shape != (len(growth), len(names)) or len(names) < 2
            or len(names) != len(set(names)) or nominee not in names or draws < 1
            or not np.isfinite(growth).all() or not np.isfinite(forecasts).all()):
        raise ValueError("Expected finite, equally aligned forecasts from every method")
    cell_ids, family, counts = np.unique(cells, return_inverse=True, return_counts=True)
    n_cells = len(cell_ids)
    rng = np.random.default_rng(seed)
    # Row zero scores the observed sample. Each resampled cell retains its own curves.
    multiplicities = rng.multinomial(n_cells, np.full(n_cells, 1 / n_cells), size=draws)
    copies = np.vstack([np.ones(n_cells), multiplicities])
    weights = copies[:, family] / (n_cells * counts[family])
    positive = growth < 0
    npos = weights @ positive
    nneg = weights @ ~positive
    both = (npos > 0) & (nneg > 0)
    metrics = {}
    summary = {}
    for j, name in enumerate(names):
        alarm = forecasts[:, j] < 0
        tp = weights @ (positive & alarm)
        fp = weights @ (~positive & alarm)
        tn = weights @ (~positive & ~alarm)
        sensitivity = _ratio(tp, npos)
        specificity = _ratio(tn, nneg)
        scores = {
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": _ratio(tp, tp + fp),
            "balanced_accuracy": (sensitivity + specificity) / 2,
            "average_precision": _weighted_ap(weights, positive, -forecasts[:, j], both),
        }
        summary[name] = {key: _finite(vec[0]) for key, vec in scores.items()}
        summary[name]["cell_bootstrap_95"] = {key: _interval(vec[1:]) for key, vec in scores.items()}
        summary[name]["curve_counts"] = {
            "tp": int(np.sum(positive & alarm)), "fp": int(np.sum(~positive & alarm)),
            "tn": int(np.sum(~positive & ~alarm)), "fn": int(np.sum(positive & ~alarm)),
        }
        metrics[name] = scores
    strongest = {}
    rivals = [name for name in names if name != nominee]
    for metric in ("balanced_accuracy", "average_precision"):
        alternatives = np.column_stack([metrics[name][metric] for name in rivals])
        best = alternatives.max(axis=1)
        advantage = metrics[nominee][metric] - best
        strongest[metric] = {
            "gain": _finite(advantage[0]),
            "best": [name for j, name in enumerate(rivals) if alternatives[0, j] == best[0]],
            "cell_bootstrap_95": _interval(advantage[1:]),
            "valid_cell_bootstraps": int(np.isfinite(advantage[1:]).sum()),
        }
    return {
        "curves": len(cells), "cell_lines": n_cells, "observed_positive_curves": int(positive.sum()),
        "weighted_prevalence": float(npos[0]), "prevalence_cell_bootstrap_95": _interval(npos[1:]),
        "draws": draws, "seed": seed, "nominee": nominee, "methods": summary, "strongest": strongest,
    }
