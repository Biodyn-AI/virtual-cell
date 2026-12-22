"""Seal two-source predictions, then read the registered alpelisib Ser473 protein measurements."""
import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from forecast_alpelisib_basal_pip3 import FIT, FORECAST, PLAN, arm_ratios
from score_flat90_transfer import RESULTS, read_json, require, save, sha

SOURCE = '61972f3f5a88ee4ad9e155d63d92d5788c0665ee560c20f8a9df72e824ccafc3'
SEAL = RESULTS / 'alpelisib_basal_matched_s473_registration.json.gz'
OUT = RESULTS / 'alpelisib_basal_matched_s473_score.json.gz'
GROUPS = {'D-0': (3, '0.1% DMSO', 'Mock'), 'B-0': (9, '1μΜ BYL719', 'Mock'),
          'D-1': (12, '0.1% DMSO', 'EGF'), 'B-1': (18, '1μΜ BYL719', 'EGF')}


def register():
    forecast = read_json(FORECAST)
    require(forecast['held_workbook_sha256'] == SOURCE and
            forecast['plan_sha256'] == sha(PLAN) and forecast['lipid_fit_sha256'] == sha(FIT),
            'Different biochemical forecast or workbook')
    receptor_only, = [r for r in forecast['admissible'] if r['basal'] == 1.]
    selected = forecast['selected']['midpoint']['row']
    return dict(parent_sha256=forecast['parent_sha256'], forecast_sha256=sha(FORECAST),
                primary_assay_sha256=SOURCE, plan_sha256=sha(PLAN), scorer_sha256=sha(Path(__file__)),
                solver_sha256=forecast['runner_sha256'], lipid_fit_sha256=sha(FIT),
                predicted={label: item['starved']['ppAKT_nmol']
                           for label, item in [('receptor_only', receptor_only), ('two_sources', selected)]})


def read_arms(cells):
    require([cells.get(f'{c}2') for c in 'DEI'] == ['AKT-473','BCOP','AKT-473'], 'Different analyte or loading control')
    arms = {}
    for group, (start, drug, stimulus) in GROUPS.items():
        replicates = []
        for row in range(start, start + 3):
            description = ' '.join(cells[f'A{row}'].split())
            require(description == f'{drug} - {stimulus} 1min' and cells[f'B{row}'].strip() == group,
                    'Unexpected matched drug and stimulus')
            phospho, loading, author = [cells[f'{c}{row}'] for c in 'DEI']
            require(all(isfinite(v) and v >= 0 for v in [phospho,loading,author]) and loading > 0, 'Invalid measurement')
            replicates.append(dict(row=row, raw=phospho, BCOP=loading, loading_normalized=phospho/loading,
                                   author_cached=author))
        arms[group] = replicates
    return arms


def summarize(groups, measure):
    def ratios(means):
        return arm_ratios({'mock':means['D-0'],'EGF':means['D-1']},
                          {'mock':means['B-0'],'EGF':means['B-1']})
    all_means = {group: mean(r[measure] for r in rows) for group, rows in groups.items()}
    leaveouts = {}
    for omit in product(range(3), repeat=4):
        omitted = dict(zip(GROUPS, omit))
        means = {group: mean(r[measure] for i,r in enumerate(rows) if i != omitted[group])
                 for group, rows in groups.items()}
        if means['D-1'] > means['D-0'] > 0:
            label = ','.join(str(groups[g][i]['row']) for g,i in omitted.items())
            leaveouts[label] = ratios(means)
    primary = ratios(all_means)
    bounds = {metric: [min(v[metric] for v in leaveouts.values()), max(v[metric] for v in leaveouts.values())]
              for metric in primary} if leaveouts else {}
    return dict(arm_means=all_means, all_rows=primary, leave_one_from_each_arm=leaveouts,
                leaveout_ranges=bounds, n_unresolved=81-len(leaveouts))


def score(path, expected_seal):
    from fit_pip3_a66_transfer import workbook_cells
    require(expected_seal == sha(SEAL) and register() == read_json(SEAL) and sha(path) == SOURCE,
            'Changed forecast, scorer, registration or held workbook')
    groups = read_arms(workbook_cells(path, 'AKT308-473'))
    summaries = {method:summarize(groups,method) for method in ('loading_normalized','author_cached','raw')}
    primary = summaries['loading_normalized']['all_rows']
    errors = {model:{m:abs(estimated-primary[m]) for m,estimated in pred.items()}
              for model,pred in register()['predicted'].items()}
    return dict(source_sha256=SOURCE, registration_sha256=expected_seal, assay='24th experiment, AKT308-473',
                physical_rows=groups, summaries=summaries, primary_absolute_error=errors)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('seal','score')); cli.add_argument('--workbook',type=Path)
    cli.add_argument('--expected-seal'); args = cli.parse_args()
    if args.action == 'seal': save(SEAL, register())
    else: save(OUT, score(args.workbook, args.expected_seal))
