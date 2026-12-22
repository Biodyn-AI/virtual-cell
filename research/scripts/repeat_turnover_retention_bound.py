"""Attainable error bound for giving every laboratory identical protein forecasts."""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.stats import spearmanr

from repeat_p21_probability109_issue import checked
from repeat_turnover_external_data import digest


def bound(observed, forecasts, names):
    # Every error and both competitors must be evaluated on the same proteins.
    shared = np.isfinite(observed).all(axis=1)
    left, right = observed[shared].T
    predictions = forecasts[shared]
    gap = np.abs(right - left)
    midpoint = (right + left) / 2
    errors = [np.abs(predictions - target[:, None]).mean(axis=0) for target in (left, right)]
    best = [int(np.argmin(e[1:])) + 1 for e in errors]
    site_errors = [float(e[i]) for e, i in zip(errors, best)]
    lower = float(gap.mean() / 2)
    same_method = int(np.argmin(errors[0] + errors[1]))
    return dict(genes=len(left), minimum_common_mae=lower,
                attaining_midpoint_mae=float((abs(midpoint - left).mean() + abs(midpoint - right).mean()) / 2),
                site_competitors=[names[i] for i in best], site_competitor_mae=site_errors,
                best_competitor_mean_mae=float(np.mean(site_errors)),
                minimum_common_excess=float(lower - np.mean(site_errors)),
                best_common_method=names[same_method], best_common_method_mae=float((errors[0] + errors[1])[same_method] / 2),
                median_observed=[float(np.median(left)), float(np.median(right))],
                philadelphia_greater=int((right > left).sum()), spearman=float(spearmanr(left, right).statistic))


def analyze(studies):
    root = studies / '2026-12-08-repeat-fibroblast-protein132'
    audit = root / 'identity_audit'
    frozen = json.loads((audit / 'dated_roster.json').read_text())
    copenhagen = checked(audit / 'dated_observed.npz', json.loads((audit / 'dated_observed.json').read_text())['outcome'])
    philadelphia = checked(root / 'outcomes/philadelphia.npz', json.loads((root / 'outcomes/philadelphia.json').read_text())['output'])
    with np.load(checked(root / 'forecasts.npz', frozen['original_bank'])) as bank:
        genes, predictions, names = bank['ids'], bank['values'], bank['names'].tolist()
    with np.load(copenhagen) as left, np.load(philadelphia) as right:
        np.testing.assert_array_equal(left['ids'], genes)
        np.testing.assert_array_equal(right['ids'], genes)
        cultures, dates = left['measured'], left['physical'].tolist()
        harvest = right['measured'][:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        outcomes = np.column_stack((np.nanmedian(cultures, axis=1), harvest))
        full = bound(outcomes, predictions, names)
        dates_removed = {}
        for index, date in enumerate(dates):
            medians = np.nanmedian(np.delete(cultures, index, axis=1), axis=1)
            dates_removed[date] = bound(np.column_stack((medians, harvest)), predictions, names)
    complete = np.isfinite(cultures).all(axis=1)
    complete_result = bound(outcomes[complete], predictions[complete], names)
    # This interval is conditional on the observed cultures. Resample paired
    # proteins and reselect both laboratory-specific references in every draw.
    shared = np.isfinite(outcomes).all(axis=1)
    left, right = outcomes[shared].T
    pred = predictions[shared, 1:]
    losses = np.column_stack((abs(right - left) / 2, abs(pred - left[:, None]), abs(pred - right[:, None])))
    rng = np.random.default_rng(20261214)
    draws = 4096
    distribution = []
    for _ in range(draws // 64):
        weights = rng.multinomial(len(left), np.full(len(left), 1 / len(left)), size=64)
        estimates = weights @ losses / len(left)
        left_error, right_error = np.split(estimates[:, 1:], 2, axis=1)
        distribution.extend(estimates[:, 0] - (left_error.min(axis=1) + right_error.min(axis=1)) / 2)
    return dict(endpoint_status='Post-registration Copenhagen dated roster; one Philadelphia harvest. Conditional on the reconstructed units.',
                original_bank=frozen['original_bank'], copenhagen=digest(copenhagen), philadelphia=digest(philadelphia),
                shared=full, all_dates_observed=complete_result, leave_one_date_out=dates_removed,
                bootstrap=dict(draws=draws, unit='jointly measured gene', interval_95_minimum_common_excess=np.quantile(distribution, [.025,.975]).tolist()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studies', type=Path)
    parser.add_argument('output', type=Path)
    arguments = parser.parse_args()
    arguments.output.write_text(json.dumps(analyze(arguments.studies), indent=2, allow_nan=False) + '\n')
