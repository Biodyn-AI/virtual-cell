"""Score frozen DAG forecasts against the unused one-minute dose and longer molecular-species assay."""
import argparse
from itertools import combinations, product
from math import isclose, isfinite, log2
from pathlib import Path
import re
from statistics import mean

from forecast_bulk_dag_transfer import CHECKPOINT_SHA, DONOR_SHA, PLAN, SCENARIOS, contrasts, scenario_path, workbook_cells
from score_egf_dag_lipid import WORKBOOK_SHA
from score_flat90_transfer import RESULTS, read_json, require, save, sha

REGISTER = RESULTS / 'bulk_dag_lipid_transfer_seal.json'
RAW_INPUT = 'PLOS2020-106-lipid-features.xlsx'
BASAL_SHA = 'dafbb2210e29763f86249f16d0a26154c85b70fbdb0222e3b5c4cfbd6ae45588'
GROUPS = [('0h_cntrl', ('B', 'C', 'D', 'E')), ('9h_EGF', ('F', 'G', 'H', 'I')),
          ('9+3h_EGF', ('R', 'S', 'T', 'U')), ('9+6h_EGF', ('AH', 'AI', 'AJ', 'AK'))]


def summarize_assay(groups):
    require(all(len(x) == 4 and all(isfinite(v) and v > 0 for v in x) for x in groups),
            'Four complete positive replicate signals are required')
    def folds(group_means):
        return [log2(value / group_means[0]) for value in group_means[1:]]
    observed = folds([mean(group) for group in groups])
    omissions = [folds(m) for m in product(*[[mean(group[:i] + group[i + 1:]) for i in range(4)]
                                               for group in groups])]
    return dict(replicates=groups, log2_fold=observed, omission_count=len(omissions), omitted_log2_folds=omissions,
                omit_one_bounds=[[min(x[i] for x in omissions), max(x[i] for x in omissions)]
                                 for i in range(len(observed))],
                geometric_mean_log2=[mean(map(log2, g)) - mean(map(log2, groups[0])) for g in groups[1:]])


def comparisons(observed, forecasts, omissions):
    scored = {}
    for name, projected in forecasts.items():
        require(len(projected) == len(observed) and all(isfinite(x) for x in projected + observed),
                'Mismatched observation and prediction clocks')
        def error(obs):
            return mean(abs(o - p) for o, p in zip(obs, projected))
        pairs = [(i, j) for i, j in combinations(range(len(observed)), 2) if observed[i] != observed[j]]
        errors = [error(obs) for obs in omissions]
        scored[name] = dict(mae=error(observed), correct_sign=sum(o * p > 0 for o, p in zip(observed, projected)),
                            ordered_pairs=[sum((observed[i] - observed[j]) * (projected[i] - projected[j]) > 0
                                               for i, j in pairs), len(pairs)], model_log2=projected,
                            omit_one_mae_range=[min(errors), max(errors)] if errors else None)
    return scored


def acute_40(path):
    cells = workbook_cells(path, '1  min  stimulation  40ng-ml')
    require([' '.join(cells[k].split()) for k in ('A1', 'A3', 'A4', 'A5', 'A6', 'A9', 'A10', 'H3', 'H4')] ==
            ['Experiment 3 - 28/02/2013', 'EGF1', 'EGF2', 'EGF3', 'EGF4', 'EGF', 'C', 'EGF 1min', 'C 1min'],
            'Unexpected treatment or control identities')
    sequence = [cells['B' + str(i)] for i in range(3, 7)]
    require(isclose(mean(sequence), cells['B9'], rel_tol=1e-6) and cells['B10'] > 0, 'Invalid experiment average')
    observed = [log2(cells['B9'] / cells['B10'])]
    raw = [cells['I3'], cells['I4']]
    require(all(v > 0 for v in raw), 'Missing source ratio')
    omissions = [[log2(mean(sequence[:i] + sequence[i + 1:]) / cells['B10'])] for i in range(4)]
    return dict(date='2013-02-28', technical_EGF=sequence, dated_control=cells['B10'], log2_fold=observed,
                raw_DAG_over_IS_EGF_mock=raw, raw_log2_fold=log2(raw[0] / raw[1]), omit_one=omissions,
                scores={str(h): comparisons(observed, read_json(scenario_path(h))['model_log2'], omissions)
                        for h in (16, 18)})


def checkpoint(path, forecasts):
    cells = workbook_cells(path, 'Raw Lipidomics Data')
    published = workbook_cells(path, 'log2 FC time points')
    layout = {int(k[1:]): v.strip() for k, v in cells.items() if re.fullmatch(r'A\d+', k) and isinstance(v, str)}
    dag_rows = {r: lipid for r, lipid in layout.items() if re.fullmatch(r'DG\(\d+:\d+\) \+NH4', lipid)}
    require(len(dag_rows) == len(set(dag_rows.values())) == 12 and 'DG(38:4) +NH4' in dag_rows.values(),
            'Unexpected DG species or duplicate ammonium adduct')
    target_row, = [r for r, lipid in dag_rows.items() if lipid == 'DG(38:4) +NH4']
    total_signal = {}
    for label, columns in GROUPS:
        for i, col in enumerate(columns, 1):
            require(cells[col + '1'] == f'{label}_{i}', 'Biological replicate assignment changed')
            values = [cells.get(f'{col}{r}') for r in layout]
            require(all(v is None or isinstance(v, float) and isfinite(v) and v >= 0 for v in values),
                    'Invalid lipid normalization universe')
            total_signal[col] = sum(v for v in values if v is not None)
    summary = {}
    for measure, rows in [('DG_38_4', [target_row]), ('sum_12_DG_signals', list(dag_rows))]:
        raw = [[sum(cells[col + str(r)] for r in rows) for col in cols] for _, cols in GROUPS]
        normalized = [[v / total_signal[c] for v, c in zip(group, cols)] for group, (_, cols) in zip(raw, GROUPS)]
        primary = summarize_assay(normalized)
        summary[measure] = dict(normalized=primary, raw_groups=raw, as_deposited=summarize_assay(raw)['log2_fold'],
                                scores=comparisons(primary['log2_fold'], forecasts, primary['omitted_log2_folds']))
    p_row, = [k[1:] for k, v in published.items() if re.fullmatch(r'B\d+', k) and v == 'DG(38:4) +NH4']
    author = [published[c + p_row] for c in 'CDE']
    # Keep the independent calculation and any discrepancy with the source summary visible.
    detail = summary['DG_38_4']
    return dict(hours=[0, 9, 12, 15], species=dag_rows, ionic_features=len(layout), sample_total_signal=total_signal,
                measurements=summary, author_38_4_log2=author,
                max_author_difference=max(abs(a - b) for a, b in zip(author, detail['normalized']['log2_fold'])),
                as_deposited_author_difference=max(abs(a - b) for a, b in zip(author, detail['as_deposited'])))


def basal_catalog(path):
    require(sha(path) == BASAL_SHA, 'Different Eiriksson source')
    cells = workbook_cells(path, 'Sheet 1')
    columns = 'KLMNOPQRS'
    require(cells['K1'] == 'MCF10A' and cells['T1'] == 'MCF7' and cells['B3'] == 'Normalized abundance',
            'Basal lipidomics sample identities changed')
    features = {v: [cells[c + k[1:]] for c in columns] for k, v in cells.items()
                if re.fullmatch(r'A\d+', k) and isinstance(v, str) and re.fullmatch(r'DG \d+:\d+', v)}
    require(len(features) == 9 and all(all(isfinite(v) and v >= 0 for v in x) for x in features.values()),
            'Unexpected measured DG roster')
    return dict(source_sha256=BASAL_SHA, sample_ids=[cells[c + '2'] for c in columns], normalized_features=features)


def register(acute, late):
    require(sha(acute) == WORKBOOK_SHA and sha(late) == CHECKPOINT_SHA, 'Source hash differs')
    files = {}
    for h, (dose, minutes) in SCENARIOS.items():
        path = scenario_path(h)
        assay = read_json(path)
        require(assay['withdrawal_h'] == h and assay['EGF_ng_ml'] == dose and assay['minutes'] == minutes and
                assay['donor']['source_sha256'] == DONOR_SHA and assay['plan_sha256'] == sha(PLAN) and
                assay['code_sha256'] == sha(Path(__file__).with_name('forecast_bulk_dag_transfer.py')),
                'Different donor, model code, plan, dose or clock')
        files[path.name] = sha(path)
    return dict(forecasts=files, donor_sha256=DONOR_SHA, high_dose_source_sha256=WORKBOOK_SHA,
                long_source_sha256=CHECKPOINT_SHA, basal_catalog_sha256=BASAL_SHA,
                historical_score_sha256=sha(RESULTS / 'acute_egf_dag_independent_score.json.gz'),
                historical_registration_sha256=sha(RESULTS / 'acute_egf_dag_joint_seal.json'),
                plan_sha256=sha(PLAN), scoring_code_sha256=sha(Path(__file__)))


def score(acute, late, basal, seal):
    require(sha(REGISTER) == seal and read_json(REGISTER) == register(acute, late), 'Acquisitions are unsealed')
    old = read_json(RESULTS / 'acute_egf_dag_independent_score.json.gz')
    original = read_json(RESULTS / 'acute_egf_dag_18h_freeze.json.gz')
    bounds = read_json(scenario_path(18))['donor']['offsets_nmol_per_cell']
    old_predictions = contrasts(original['arms'], 'matched_vehicle', bounds)
    increasing = all(a < b for a, b in zip(original['arms']['EGF']['total'][1:], original['arms']['EGF']['total'][2:]))
    decreasing = all(a >= b for a, b in zip(original['arms']['vehicle']['total'][1:], original['arms']['vehicle']['total'][2:]))
    measured = old['comparisons']['18']['total']['normalized']['observed_log2']
    return dict(seal_sha256=seal, catalog=basal_catalog(basal), high_dose=acute_40(acute),
                long_course=checkpoint(late, read_json(scenario_path(48))['model_log2']),
                known_10ng=dict(observed_log2=measured, scores=comparisons(measured, old_predictions, []),
                                treated_increases=increasing, vehicle_nonincreases=decreasing,
                                matched_spike_ratios=[r['raw_mock'] for r in old['measured']]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('seal', 'score'))
    parser.add_argument('acute', type=Path)
    parser.add_argument('late', type=Path)
    parser.add_argument('--basal', type=Path)
    parser.add_argument('--seal')
    opts = parser.parse_args()
    output = REGISTER if opts.mode == 'seal' else RESULTS / 'bulk_dag_lipid_transfer_score.json.gz'
    payload = register(opts.acute, opts.late) if opts.mode == 'seal' else score(opts.acute, opts.late, opts.basal, opts.seal)
    save(output, payload)
    print(sha(output))
