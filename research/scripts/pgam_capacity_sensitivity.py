"""Retrospective, one-parameter glycolysis sensitivity using the no-load V3 baseline."""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/pgam_capacity_sensitivity.py'
TEST = 'tests/test_pgam_capacity_sensitivity.py'
OUTPUT = 'results/pgam_capacity_sensitivity.json'
FORECAST = 'scripts/predict_egf_glycolysis.py'
FORECAST_SHA = 'b11450008631ea14fbc9426fd37195fdecf436d46111c72f01989f39d9e3ea77'
FACTORS = (1.,1.25,2.,4.)
MINUTES = (0.,5.,60.,1440.,2880.)
TARGETS = ('ThreePG','F16BP','PEP')


def need(test, message):
    if not test:
        raise ValueError(message)


def capacity_step(original, multiplier):
    need(multiplier in FACTORS and original['PGM_Vmax']==3000,'Unexpected multiplier or nominal Vmax')
    return dict(original,PGM_Vmax=original['PGM_Vmax']*multiplier)


def check_stoichiometry(core):
    j = core.RATE_NAMES.index('PGM')
    column = {name:core.STOICHIOMETRY[i][j] for i,name in enumerate(core.STATE_NAMES) if core.STOICHIOMETRY[i][j]}
    need(column=={'ThreePG':-1,'TwoPG':1},'Reversible mutase column')


def direction(tight, standard):
    # This is a numerical sign check, independent of biological significance.
    a,b = math.log2(tight),math.log2(standard)
    if a*b<=0 or abs(a)<=abs(a-b)+32*sys.float_info.epsilon:
        return 'unresolved'
    return 'up' if a>0 else 'down'


def digest(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def simulation(report, parent):
    import numpy as np
    from scipy.integrate import solve_ivp
    from vhcell import glycolysis_minute_reference_v1 as core

    pins = parent['PINS']
    for key in (parent['RAW'],parent['V1'],parent['V3'],parent['REVIEW'],'src/vhcell/glycolysis_minute_reference_v1.py'):
        need(digest(key)==pins[key],'Pinned input '+key)
    review = parent['read_json'](parent['REVIEW'])
    need(review['passed'] and review['raw']['sha256']==pins[parent['RAW']],'V3 parent acceptance')
    legacy = runpy.run_path(str(ROOT/parent['V1']))
    reduction = runpy.run_path(str(ROOT/parent['V3']))
    reduction['validate_reduction'](core)
    check_stoichiometry(core)
    active,omitted = reduction['reduction_indices'](core.STATE_NAMES,29)
    target_indices = [core.STATE_NAMES.index(n) for n in TARGETS]
    defaults = core.nominal_parameters()
    times = np.asarray(MINUTES)
    arrays = {}
    rates = {}
    worst = 0.
    anchor_max = 0.
    with np.load(ROOT/parent['RAW'],allow_pickle=False) as archive:
        for grade,(_,rtol,atol,baseline) in parent['PRECISIONS'].items():
            initial = archive[baseline+'_baseline_states'][:,-1].copy()
            need(initial.shape==(29,) and np.isfinite(initial).all() and (initial>=0).all() and
                 (initial[27:]==0).all(),'No-load initial state')
            for factor in FACTORS:
                p = capacity_step(defaults,factor)
                report['last_case'] = [grade,factor]
                zero = legacy['continuous_rhs'](core,p,lambda seconds:0.,volume=5.25e-12)
                rhs = reduction['make_reduced_rhs'](np,zero,initial,active,omitted,report,grade,core.STATE_NAMES)
                sol = solve_ivp(rhs,(0,MINUTES[-1]),initial[list(active)].copy(),method='BDF',
                                first_step=1e-8,t_eval=times,rtol=rtol,atol=np.array([atol]*28+[1e-32])[list(active)])
                need(sol.success and np.array_equal(sol.t,times),'Full time grid required')
                states = reduction['expand_state'](np,sol.y,initial,active)
                need(np.array_equal(states[:,0],initial) and (states[27:]==0).all() and
                     np.isfinite(states).all() and (states>=0).all(),'Initial state, empty meter or domain failure')
                arrays[grade,factor] = states
                if factor==1.:
                    prior = archive[baseline+'_zero_states']
                    need(prior.shape==(29,10) and archive[baseline+'_zero_times'][-1]==1440.,'24 h no-load reference')
                    anchor_max = max(anchor_max,*parent['metabolic_error'](np,states[:,-2],prior[:,-1]))
                if grade=='tight':
                    worst = max(worst,*parent['metabolic_error'](np,states,arrays['standard',factor]))
                    rates[str(factor)] = [core.rates(dict(zip(core.STATE_NAMES,map(float,col[:27]))),p)['PGM']
                                          for col in states.T]
    need(defaults==core.nominal_parameters(),'Defaults mutated')
    controls = {g:arrays[g,1.][target_indices,:].T for g in parent['PRECISIONS']}
    need(all((values>0).all() for values in controls.values()),'Undefined reference fold')
    report.update(tight_control_M=controls['tight'].tolist(),folds={},tight_PGM_net_rate_M_per_min=rates,
                  max_29_state_scaled_error=worst,max_no_load_anchor_scaled_error=anchor_max)
    for factor in FACTORS:
        factors = {g:arrays[g,factor][target_indices,:].T / controls[g] for g in controls}
        a,b = factors['tight'],factors['standard']
        need((a>0).all() and (b>0).all(),'Undefined log fold')
        report['folds'][str(factor)] = dict(tight=a.tolist(),max_log2_spread=float(np.max(abs(np.log2(a)-np.log2(b)))),
            direction=[[direction(x,y) for x,y in zip(row,other)] for row,other in zip(a,b)])
    need(max(worst,anchor_max)<=1.,'Convergence or anchor check failed')


def main():
    need(sys.platform=='linux' and os.sched_getaffinity(0)=={0} and not (ROOT/OUTPUT).exists(),'Fresh CPU0 run')
    need(digest(FORECAST)==FORECAST_SHA,'Forecast helper identity')
    sys.path.insert(0,str(ROOT/'src'))
    parent = runpy.run_path(str(ROOT/FORECAST))
    report = dict(passed=False,minutes=MINUTES,stock_order=TARGETS,capacity='PGM_Vmax',
        initial_condition='V3 precision-specific 100-minute no-load endpoint',parent_sha256=parent['PINS'][parent['RAW']],
        code_sha256=digest(SELF),DUSP6_load=False,retrospective=True,fitted_parameters=0,
        interpretation='Single capacity step scales both directions at fixed abundance and equilibrium constant. '
                       'Multipliers are hypothetical; relative stocks are concentrations and rates are model-derived.')
    try:
        simulation(report,parent)
        report['passed']=True
    except Exception as error:
        report['failure']=dict(type=type(error).__name__,message=str(error)[:300])
    payload=parent['encoded'](report)
    need(len(payload)+sum((ROOT/name).stat().st_size for name in (SELF,TEST))<=16384,'16 KiB limit')
    with (ROOT/OUTPUT).open('xb') as output:
        need(output.write(payload)==len(payload),'Incomplete output')
    return report['passed']


if __name__=='__main__':
    raise SystemExit(0 if main() else 1)
