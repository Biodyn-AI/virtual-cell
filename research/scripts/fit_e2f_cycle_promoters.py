"""Fit one cycle RNA gain to four matched 24h folds, then freeze two external time courses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fit_erk_rna_response import background, forecast, solve
from native_rna_coverage import read, write
from vhcell.dusp6_feedback import ACTIVITY
from vhcell.e2f_cycle_promoters import DRIVER, GAIN, TARGETS, apply_cycle_gain
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

RESULTS = ROOT / 'results'
TRAINING = RESULTS / 'native_rna_141_score.json.gz'
FIT = RESULTS / 'e2f_cycle_fit.json.gz'
GRIDS = {'GSE254479': [0,540,720,900], 'GSE24391': [0,20,40,60,120,240,480]}
PANEL = tuple(TARGETS)
GAIN_GRID = (0, 1, 2, 4, 8, 16, 32, 64, 128)


def fit(source, *, stages=1):
    training = read(TRAINING)
    observed = np.array([training['genes'][gene]['observed_log2'] for gene in PANEL])
    if training['series'] != 'GSE282654' or any(training['genes'][gene]['reasons'] for gene in PANEL):
        raise ValueError('Expected four eligible development genes')
    rhs = ConcentrationRHS(apply_cycle_gain(source, 0, stages=stages), {n: 0. for n in LIGANDS})
    rows = [rhs.species.index('m_'+gene) for gene in PANEL]
    minutes = [0, 60, 180, 360, 540, 720, 900, 1080, 1440]
    trace = {}
    losses = {}
    endpoints = {}
    for gain in GAIN_GRID:
        # Starting from the same raw state for each gain retains closed-loop
        # feedback during both preparation and EGF/PBS evolution.
        rhs.roadrunner[GAIN] = gain
        initial = preincubate(rhs, 18*3600, rtol=1e-9, atol=1e-14).y[:,-1]
        samples = {}
        for group, dose in (('EGF',1.56), ('PBS',0.)):
            start = add_ligand_bolus(rhs.species,initial,'E',dose)
            states = solve(rhs,start,minutes,1e-9).y
            samples[group] = states[rows,-1]
            if gain == 0:
                names = ('E2F','pRB','pRBp',ACTIVITY,DRIVER)
                if stages == 3:
                    names += ('cycle_growth_stage1','cycle_growth_stage2')
                concentrations = {name:states[rhs.species.index(name)] for name in names}
                gate = concentrations['E2F'] * 10/(10+concentrations['pRB']) * 200/(200+concentrations['pRBp'])
                trace[group] = {**{n:v.tolist() for n,v in concentrations.items()}, 'native_active_e2f':gate.tolist()}
        folds = samples['EGF']/samples['PBS']
        if not np.isfinite(folds).all() or np.min(folds) <= 0:
            raise ValueError('Invalid development folds')
        endpoints[gain] = dict(zip(PANEL,folds.tolist()))
        losses[gain] = float(np.mean(np.abs(np.log2(folds) - observed)))
        print('gain',gain,'log2 MAE',losses[gain],flush=True)
    chosen = min(GAIN_GRID,key=lambda gain:(losses[gain],gain))
    variant = apply_cycle_gain(source,chosen,stages=stages)
    replay = forecast(variant,PANEL,'GSE282654')
    for gene in PANEL:
        fold = replay['models']['erk_gene_gain'][gene]['rna_fold'][-1]
        if not np.isclose(fold,endpoints[chosen][gene],rtol=1e-7,atol=1e-10):
            raise ValueError('Serialized fitted SBML failed to reproduce the training trajectory')
    return dict(training='GSE282654', training_sha256=sha256(TRAINING.read_bytes()).hexdigest(),
                observed_log2=dict(zip(PANEL,observed.tolist())), grid_mae_log2=losses,
                grid_endpoint_folds=endpoints, chosen_gain=chosen, source_minutes=minutes,
                unfitted_source_traces=trace, fitted_sbml_sha256=replay['sbml_sha256'],
                training_solver_precision=replay['all_state_precision'])


def predict_arm(source, arm):
    reports = read(FIT) if arm=='e2f_cycle' else None
    model = apply_cycle_gain(source,reports['chosen_gain']) if reports else source
    if reports and sha256(model.encode()).hexdigest() != reports['fitted_sbml_sha256']:
        raise ValueError('Unexpected fitted SBML')
    # Both external protocols use the same preparation and dose. Integrating
    # once on the union of their requested times preserves the exact shared start.
    minutes = sorted(set().union(*GRIDS.values()))
    return forecast(model,PANEL,'combined_external',protocol=(48,3.12,minutes))


def combine():
    arms = {arm:read(Path('/tmp') / ('e2f_cycle_arm_'+arm+'.json.gz')) for arm in ('selected','e2f_cycle')}
    for series, minutes in GRIDS.items():
        record = dict(series=series, deprivation_hours=48, bolus_nM=3.12, rna_minutes=minutes,
                      training_sha256=sha256(FIT.read_bytes()).hexdigest(), models={}, provenance={})
        for arm, outcome in arms.items():
            positions = [outcome['rna_minutes'].index(t) for t in minutes]
            values = outcome['models']['erk_gene_gain']
            record['models'][arm] = {g:{'rna_fold':[values[g]['rna_fold'][i] for i in positions]} for g in PANEL}
            record['provenance'][arm] = {k:outcome[k] for k in ('sbml_sha256','all_state_precision')}
        write(RESULTS / ('e2f_cycle_'+series.lower()+'_forecast.json.gz'),record)
        raw = json.dumps(record,separators=(',',':'),allow_nan=False).encode()
        path = Path('/tmp') / ('e2f_cycle_'+series.lower()+'_forecast.json')
        with path.open('xb') as file:
            file.write(raw)
        print(series,path,sha256(raw).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit','selected','e2f_cycle','combine'))
    action = parser.parse_args().action
    if action == 'combine':
        combine()
    elif action == 'fit':
        write(FIT,fit(background()))
    else:
        write(Path('/tmp') / ('e2f_cycle_arm_'+action+'.json.gz'),predict_arm(background(),action))


if __name__ == '__main__':
    main()
