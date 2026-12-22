"""Calibrate capture–recapture and matched marginal controls using whole labeled acquisition groups."""

import numpy as np
from repeat_label_free_count_models import group_folds


def estimators(calibration, counts, groups, receiving):
    observed = np.log2(1 + np.asarray(counts))
    if len(calibration) != len(observed) or len(groups) != len(observed):
        raise ValueError("Reference fields, counts and physical groups must align")
    fields = calibration + receiving
    n = len(calibration)
    configs = [(r, m) for r in (2, 4, 8) for m in (1, 2)]
    out = {}
    for pair in ("real", "shift"):
        for feature in ("chapman", "matched", "union", "bright", "dark"):
            if pair == "shift" and feature in ("bright", "dark"):
                continue
            keys = [f"match_{pair}_r{r}_m{m}_{feature}" for r, m in configs]
            values = np.log2(1 + np.asarray([[row[k] for k in keys] for row in fields]))
            errors = []
            for train, test in group_folds(groups):
                offset = np.median(observed[train, None] - values[train], axis=0)
                mistakes = np.abs(observed[test, None] - values[test] - offset)
                errors.extend(
                    mistakes[np.asarray(groups)[test] == k].mean(0)
                    for k in np.unique(np.asarray(groups)[test])
                )
            best = int(np.argmin(np.mean(errors, axis=0)))
            offset = np.median(observed - values[:n, best])
            log_response = values[n:, best] + offset
            name = (
                "coupling/real_chapman"
                if (pair, feature) == ("real", "chapman")
                else f"control/{pair}_{feature}"
            )
            out[name] = np.exp2(np.clip(log_response, 0, 30)) - 1
    return out


def choose_nominee(study_scores, study_identical, fallback):
    if len(study_scores) != 4 or set(study_scores) != set(study_identical):
        raise ValueError("Nomination requires the four historical study evaluations")
    candidate_names = set(next(iter(study_scores.values())))
    if any(set(scores) != candidate_names for scores in study_scores.values()):
        raise ValueError("Inconsistent historical candidate field")
    averages = {
        name: float(np.mean([values[name] for values in study_scores.values()]))
        for name in sorted(candidate_names)
    }
    eligible = [
        name
        for name in averages
        if sum(not matches[name] for matches in study_identical.values()) >= 2
    ]
    return {
        "nominee": min(eligible, key=lambda k: (averages[k], k))
        if eligible
        else fallback,
        "eligible": eligible,
        "fallback": not bool(eligible),
        "mean_study_log_error": averages,
        "per_study": study_scores,
        "identical_noncoupled": study_identical,
    }
