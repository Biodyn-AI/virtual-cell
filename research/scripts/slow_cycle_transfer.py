"""Fit, simulate, or export the registered three-stage cell-cycle RNA variant."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from fit_e2f_cycle_promoters import FIT, PANEL, RESULTS, fit
from fit_erk_rna_response import background, solve
from native_rna_coverage import read, write
from predict_egf_glycolysis import scaled
from score_broad_rna_transfer import aggregate, error_scores
from vhcell.e2f_cycle_promoters import apply_cycle_gain
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

SLOW_FIT = RESULTS / 'slow_cycle_fit.json.gz'
ARMS = ('selected','e2f_cycle','e2f_slow_cycle')
GRIDS = {'GSE53405':(18,1.56,[0,20,40,60,120,240]),
         'GSE6784':(24,3.12,[0,20,40,60,120,240,480]),
         'GSE24391':(48,3.12,[0,20,40,60,120,240,480]),
         'GSE254479':(48,3.12,[0,540,720,900])}


def fitted_model(arm):
    parent = background()
    if arm == 'selected':
        return parent
    slow = arm == 'e2f_slow_cycle'
    fitted = read(SLOW_FIT if slow else FIT)
    model = apply_cycle_gain(parent,fitted['chosen_gain'],stages=3 if slow else 1)
    if sha256(model.encode()).hexdigest() != fitted['fitted_sbml_sha256']:
        raise ValueError('Registered fitted cell-cycle model failed SHA check')
    return model


def simulate(arm):
    model = fitted_model(arm)
    rhs = ConcentrationRHS(model,{n:0. for n in LIGANDS})
    indices = [rhs.species.index('m_'+g) for g in PANEL]
    previous = {}
    reports = {}
    for rtol in (1e-9,1e-11):
        prep = preincubate(rhs,48*3600,rtol=rtol,atol=1e-14,sample_seconds=(18*3600,24*3600))
        prep_states = {int(t/3600):values for t,values in zip(prep.t,prep.y.T)}
        for cohort,(hours,dose,minutes) in GRIDS.items():
            stock = prep_states[hours]
            pulse = add_ligand_bolus(rhs.species,stock,'E',dose)
            treated = solve(rhs,pulse,minutes,rtol).y
            if cohort in previous:
                prior_prep, prior_egf = previous[cohort]
                errors = {'preparation':scaled(np,prior_prep,stock,1e-9), 'EGF':scaled(np,prior_egf,treated,1e-9)}
                if max(errors.values()) > 1:
                    raise ValueError(f'{cohort} failed full-state precision comparison: {errors}')
                folds = treated[indices]/stock[indices,None]
                if not np.isfinite(folds).all() or folds.min() <= 0 or not np.all(folds[:,0] == 1):
                    raise ValueError('Invalid time-zero fold')
                reports[cohort] = dict(provenance=dict(sbml_sha256=sha256(model.encode()).hexdigest(),
                                                        all_state_precision=errors),
                                       genes={g:{'rna_fold':fs.tolist()} for g,fs in zip(PANEL,folds)})
            previous[cohort] = stock,treated
    return reports


def combine():
    forecasts = {arm:read(Path('/tmp')/('slow_cycle_arm_'+arm+'.json.gz')) for arm in ARMS}
    for series,(hours,dose,minutes) in GRIDS.items():
        record = dict(series=series, deprivation_hours=hours, bolus_nM=dose, rna_minutes=minutes,
                      slow_fit_sha256=sha256(SLOW_FIT.read_bytes()).hexdigest(),
                      models={arm:cohorts[series]['genes'] for arm,cohorts in forecasts.items()},
                      provenance={arm:cohorts[series]['provenance'] for arm,cohorts in forecasts.items()})
        if series in ('GSE254479','GSE24391'):
            original = read(RESULTS / ('e2f_cycle_'+series.lower()+'_forecast.json.gz'))
            delta = max(abs(np.log2(f/p)) for arm in ARMS[:2] for gene in PANEL
                        for f,p in zip(record['models'][arm][gene]['rna_fold'],
                                       original['models'][arm][gene]['rna_fold']))
            if delta > 1e-7:
                raise ValueError('Historical parent or original forecast changed')
            record['max_original_log2_difference'] = float(delta)
        write(RESULTS/('slow_cycle_'+series.lower()+'_forecast.json.gz'),record)
        raw = json.dumps(record,separators=(',',':'),allow_nan=False).encode()
        path = Path('/tmp')/('slow_cycle_'+series.lower()+'_forecast.json')
        with path.open('xb') as handle:
            handle.write(raw)
        print(series,path,sha256(raw).hexdigest())


def historical_scores(rows, models):
    if set(rows) != set(PANEL) or set(models) != set(ARMS):
        raise ValueError('Incomplete historical four-gene panel')
    overall, first = {}, {}
    for g in PANEL:
        measured = rows[g]['observed_log2']
        curves = {arm:models[arm][g]['rna_fold'] for arm in ARMS}
        overall[g] = error_scores(measured,curves)
        first[g] = error_scores(measured,curves,[1])
    return dict(all=aggregate(overall,PANEL),first_sample=aggregate(first,PANEL),genes=overall)


def retrospective():
    report = {}
    for study in ('GSE24391','GSE254479'):
        source = RESULTS/('e2f_cycle_'+study.lower()+'_score.json.gz')
        prediction = RESULTS/('slow_cycle_'+study.lower()+'_forecast.json.gz')
        scores = historical_scores(read(source)['genes'],read(prediction)['models'])
        report[study] = dict(scores, historical_score_sha256=sha256(source.read_bytes()).hexdigest(),
                             forecast_sha256=sha256(prediction.read_bytes()).hexdigest())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('fit','export','combine','retrospective',*ARMS))
    parser.add_argument('--output',type=Path,help='Unused path for the exported SBML')
    args = parser.parse_args()
    if args.action == 'fit':
        write(SLOW_FIT,fit(background(),stages=3))
    elif args.action == 'export':
        if args.output is None:
            parser.error('export requires --output')
        with args.output.open('x') as stream:
            stream.write(fitted_model('e2f_slow_cycle'))
    elif args.action == 'retrospective':
        write(RESULTS/'slow_cycle_historical_score.json.gz',retrospective())
    elif args.action == 'combine':
        combine()
    else:
        write(Path('/tmp')/('slow_cycle_arm_'+args.action+'.json.gz'),simulate(args.action))


if __name__ == '__main__':
    main()
