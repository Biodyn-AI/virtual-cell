"""Challenge three frozen endogenous MYC kinetics models with the Gross EGF/PBS RPPA time series."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import statistics

from golan_lavi_rppa_replicates import download
from score_dusp6_gse282654 import need, sha
from score_gross_rppa_erk import HOURS, MATRIX_SHA256, MATRIX_SIZE, MATRIX_URL, MIRROR, observed_contrasts

TARGET = 'c-Myc'
SCENARIOS = ('current', 'turnover_only', 'turnover_balanced')
ANNOTATION = (MIRROR + 'MDD_RPPA_antibodyAnnotations.csv', 16413,
              '8246fb3191b93d8604eb41cbd04e8dfd0c0bf3ac1a19f40fb52f5375dd508589')


def annotation(text):
    matches = [row for row in csv.DictReader(io.StringIO(text))
               if row['MDD_style'] == TARGET or row['Symbols'] == 'MYC']
    need(len(matches) == 1 and matches[0]['MDD_style'] == TARGET and matches[0]['Symbols'] == 'MYC'
         and matches[0]['MDD'] == 'c-Myc-R-C' and matches[0]['Sites'] == 'NA', 'TOTAL_MYC_ANNOTATION')
    return {key: matches[0][key] for key in ('MDD', 'MDD_style', 'Symbols', 'Sites')}


def forecasts(document):
    need(document.get('hours') == list(HOURS) and all(type(t) is int for t in document['hours'])
         and document.get('preincubation_hours') == 18 and document.get('egf_nM') == 1.56,
         'CULTURE_CONTEXT')
    models = document.get('models')
    need(isinstance(models, dict) and set(models) == set(SCENARIOS), 'SCENARIOS')
    folds = {}
    for name, values in models.items():
        ratio = values.get('egf_over_pbs_fold') if isinstance(values, dict) else None
        need(isinstance(ratio, list) and len(ratio) == len(HOURS) and
             all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in ratio), 'POSITIVE_RATIOS')
        folds[name] = [math.log2(v) for v in ratio]
    return folds


def score(measured, predicted):
    # First visit has no experimental predecessor. Both arms had the same pretreatment.
    with_comparators = {**predicted, 'no_change': [0.0] * len(HOURS), 'persistence': [0.0, *measured[:-1]]}
    scored = {}
    for name, course in with_comparators.items():
        signed = [v - observed for v, observed in zip(course, measured)]
        absolute = [abs(v) for v in signed]
        scored[name] = {'predicted_log2': course, 'signed_error_log2': signed,
                        'absolute_error_log2': absolute, 'mae_log2': statistics.mean(absolute)}
    for name in SCENARIOS:
        for baseline in ('no_change', 'persistence', 'current'):
            scored[name]['skill_vs_' + baseline + '_log2'] = scored[baseline]['mae_log2'] - scored[name]['mae_log2']
    return scored


def evaluate(path, digest):
    payload = path.read_bytes()
    need(sha(payload) == digest, 'FORECAST_SHA')
    predictions = forecasts(json.loads(payload))
    target = annotation(download(*ANNOTATION).decode())
    contrasts = observed_contrasts(download(MATRIX_URL, MATRIX_SIZE, MATRIX_SHA256).decode(), TARGET)
    return {'source': 'Gross 2022 Collection 1, parental MCF10A, 10 ng/mL EGF vs same-time PBS',
            'entity': 'syn20573132.1', 'hours': HOURS, 'target': target,
            'deprivation_hours': 18, 'egf_nM': 1.56, 'release_url': MATRIX_URL, 'release_sha256': MATRIX_SHA256,
            'annotation_url': ANNOTATION[0], 'annotation_sha256': ANNOTATION[2],
            'forecast_sha256': digest, 'scorer_sha256': sha(Path(__file__).read_bytes()),
            'reader_sha256': sha(Path(__file__).with_name('score_gross_rppa_erk.py').read_bytes()),
            'observed_log2_egf_over_pbs': contrasts, 'scores': score(contrasts, predictions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast', type=Path, required=True)
    parser.add_argument('--forecast-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.forecast, args.forecast_sha256), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
