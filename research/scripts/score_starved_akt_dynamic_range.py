"""Score the independently collected, same-laboratory acute alpelisib AKT replication."""
import argparse
from math import isfinite, log2
from pathlib import Path

from fit_starved_akt_dynamic_range import DONOR, FIT, OUT, PLAN, quantities
from score_flat90_transfer import RESULTS, read_json, require, save, sha

WORKBOOK = '6a0e1c5158a3c108d50b7ad5de2951659745a0c6436d70bae8716fa4316ce072'
SEAL = RESULTS/'starved_akt_dynamic_range_registration.json.gz'
SCORE = RESULTS/'starved_akt_dynamic_range_experiment23.json.gz'


def registration():
    fitted = read_json(OUT)
    require(all(fitted['source_sha256'][p.name]==sha(p) for p in [DONOR,FIT,PLAN]) and
            fitted['max_log_solver_difference']<1e-3, 'Changed source or unresolved numerical projection')
    preds={k:v['metrics']['ppAKT_nmol']['1'] for k,v in fitted['tight'].items()}
    return dict(workbook_sha256=WORKBOOK,forecast_sha256=sha(OUT),plan_sha256=sha(PLAN),
                scorer_sha256=sha(Path(__file__)),predictions=dict(**preds,empirical_repeat=fitted['donor_naive_repeat']))


def summary_arms(cells):
    out = {}
    for experiment,first in [('23rd',3),('24th',12)]:
        require(' '.join(cells[f'A{first-2}'].split())==f'{experiment} experiment' and cells[f'C{first-1}']=='AKT-473',
                'Different experimental run or site')
        arms={'vehicle':{},'drug':{}}
        for offset,condition,identity,stimulus in [(0,'D-0','vehicle','mock'),(2,'B-0','drug','mock'),
                                                  (3,'D-1','vehicle','EGF'),(5,'B-1','drug','EGF')]:
            row=first+offset;value=cells[f'C{row}']
            require(cells[f'A{row}'].strip()==condition and isfinite(value) and value>0,
                    'Unexpected treatment, clock or nonpositive site signal')
            arms[identity][stimulus]=value
        out[experiment]=arms
    return out


def score(workbook, expected):
    from fit_pip3_a66_transfer import workbook_cells
    require(sha(workbook)==WORKBOOK and sha(SEAL)==expected and registration()==read_json(SEAL),
            'Changed held workbook, forecasts or registration')
    sources=summary_arms(workbook_cells(workbook,'AKT 308-473'))
    observed={label:quantities(arms['vehicle'],arms['drug']) for label,arms in sources.items()}
    errors={}
    for label,model in registration()['predictions'].items():
        errors[label]={m:dict(ratio_absolute=abs(y-observed['23rd'][m]),log2_absolute=abs(log2(y/observed['23rd'][m])))
                       for m,y in model.items()}
    consistency={m:observed['24th'][m]-y for m,y in registration()['predictions']['empirical_repeat'].items()}
    return dict(registered_forecasts_sha256=expected,source_sha256=WORKBOOK,physical_arm_values=sources,
                observed=observed,experiment23_errors=errors,experiment24_aggregate_minus_original=consistency)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('seal','score'));cli.add_argument('--workbook',type=Path);cli.add_argument('--digest')
    args=cli.parse_args()
    if args.action=='seal': save(SEAL,registration())
    else: save(SCORE,score(args.workbook,args.digest))
