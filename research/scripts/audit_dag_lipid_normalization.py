"""Reconstruct every eligible published late-lipid contrast to establish the workbook's normalization."""
import argparse
from collections import Counter
from math import isfinite, log2
from pathlib import Path
import re
from statistics import mean, median

from forecast_bulk_dag_transfer import CHECKPOINT_SHA, scenario_path, workbook_cells
from forecast_dag_free_clearance import RATES, output
from score_bulk_dag_transfer import GROUPS, comparisons, summarize_assay
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def publication_errors(groups, totals, published):
    def deviations(values):
        reference = mean(values[0])
        return [abs(a - log2(mean(g) / reference)) for a, g in zip(published, values[1:])]
    normalized = [[value / total for value, total in zip(group, reference)] for group, reference in zip(groups, totals)]
    return deviations(groups), deviations(normalized)


def audit(source):
    require(sha(source) == CHECKPOINT_SHA, 'Late lipid source changed')
    native_path = RESULTS / 'bulk_dag_lipid_transfer_score.json.gz'
    original = read_json(native_path)['long_course']
    raw = workbook_cells(source, 'Raw Lipidomics Data')
    published = workbook_cells(source, 'log2 FC time points')
    features = {k[1:]: v for k, v in raw.items() if re.fullmatch(r'A\d+', k) and isinstance(v, str)}
    summaries = {k[1:]: v for k, v in published.items() if re.fullmatch(r'B\d+', k) and isinstance(v, str) and k != 'B2'}
    unique_raw, unique_published = Counter(features.values()), Counter(summaries.values())
    summary_rows = {v: k for k, v in summaries.items() if unique_published[v] == 1}
    denominators = [[original['sample_total_signal'][c] for c in cols] for _, cols in GROUPS]
    released_error, reclosed_error, skipped = [], [], {}
    for row, lipid in features.items():
        if unique_raw[lipid] != 1 or lipid not in summary_rows:
            skipped[row] = 'no unique named summary'
            continue
        group = [[raw.get(c + row) for c in cols] for _, cols in GROUPS]
        observed = [published.get(c + summary_rows[lipid]) for c in 'CDE']
        if any(not isinstance(x, float) or not isfinite(x) or x <= 0 for g in group for x in g):
            skipped[row] = 'missing or nonpositive intensity'
            continue
        if any(not isinstance(x, float) or not isfinite(x) for x in observed):
            skipped[row] = 'missing or nonfinite published summary'
            continue
        a, b = publication_errors(group, denominators, observed)
        released_error.extend(a)
        reclosed_error.extend(b)
    require(released_error, 'No comparable published lipid summaries')
    def describe(errors):
        return dict(count=len(errors), max=max(errors), median=median(errors), exact_to_1e_9=sum(e < 1e-9 for e in errors))
    forecasts = {'native': read_json(scenario_path(48))['model_log2'],
                 **{v: read_json(output(v))['cases']['20']['model_log2'] for v in RATES}}
    scored = {}
    for feature, record in original['measurements'].items():
        sample = summarize_assay(record['raw_groups'])
        scored[feature] = dict(observed=sample, scores={v: comparisons(sample['log2_fold'], forecast,
                                           sample['omitted_log2_folds']) for v, forecast in forecasts.items()})
    return dict(source_sha256=sha(source), original_score_sha256=sha(native_path),
                script_sha256=sha(Path(__file__)), enrolled_raw_features=len(features),
                scored=describe(released_error), renormalized=describe(reclosed_error), skipped=skipped,
                published_normalization_assessment=scored)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    path = RESULTS / 'dag_lipid_normalization_recovery.json.gz'
    save(path, audit(args.source))
    print(sha(path))
