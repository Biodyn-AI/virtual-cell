"""Opt-in retrospective glycolysis hypotheses; no default model is edited.

Only F16BP and ThreePG at 24 h enter parameter estimation. All measurements
were historically visible, so the split is retrospective rather than blinded.
The regulatory inputs are effective kinetic hypotheses, not phosphosite
occupancies or a calibrated signaling-to-enzyme transfer function.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import runpy
import signal
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/egf_glycolysis_regulation.py'
TEST = 'tests/test_egf_glycolysis_regulation.py'
OUTPUT = 'results/egf_glycolysis_regulation.json'
REPORT = 'docs/EGF_GLYCOLYSIS_REGULATION.md'
FORECAST = 'scripts/predict_egf_glycolysis.py'
SCORE = 'results/egf_glycolysis_metabolomics_score.json'
ASSAY = 'results/mcf10a_egf_polar_metabolites.json'
PINS = {
    FORECAST: 'b11450008631ea14fbc9426fd37195fdecf436d46111c72f01989f39d9e3ea77',
    SCORE: '49eb172d42ebca7ff5a93953a2974bcb9922f8be0faa5405d88ac5fb5a84927a',
    ASSAY: '7b552feb03075fa3b7272b190ce19b852e6d5f31772c91f85a1556652dd5b27b',
}
STOCKS = ('ATP', 'ADP', 'AMP', 'G6P', 'F6P', 'F16BP', 'ThreePG', 'PEP', 'Lactate')
FIT_ANALYTES = ('F16BP', 'ThreePG')
TIMES = (0., 5., 60., 1440., 2880.)
HYPOTHESES = ('PKM2_only', 'PKM2_PGAM', 'PKM2_F26BP')
PROTOCOL = dict(
    fit_hours=[24], fit_analytes=list(FIT_ANALYTES),
    temporal_holdout_hours=[48], heldout_analytes_24h=[n for n in STOCKS if n not in FIT_ANALYTES],
    target_history_already_visible=True, retrospective=True,
    objective='Equal-weight squared log2 residuals against geometric mean of the two run ratios',
    PKM2_effective_capacity_fraction=[.001, 1.], PGAM_capacity_multiplier=[1., 8.],
    F26BP_fixed_regulatory_input_uM=[0., 10.],
    hypotheses=list(HYPOTHESES), fit_max_nfev_per_start=25,
    starts=dict(PKM2_only=[[.75], [.25], [.05]], PKM2_PGAM=[[.25, 2.], [.05, 4.]],
                PKM2_F26BP=[[.25, .3], [.05, 3.]]),
    parameterization='Natural log capacity factors; F26BP concentration in micromolar',
    selection='Smallest 24h training sum of squares; within 1e-5 prefer fewer parameters',
    optimizer_internal_projection='Every residual evaluation counted and SHA256 framed canonical JSON+LF; intermediate solve arrays not retained',
    fit_precision='standard', minimum_precision_required='standard+tight',
    comparison_relative=1e-5, comparison_absolute_M=1e-10, comparison_absolute_meter_mol=1e-26,
    no_load_baseline='Precision-specific accepted V3 100-minute endpoint',
    first_step_min=1e-8, DUSP6_load=False, target_volume_L=5.25e-12,
    persistence='At48h carry each measured24h log ratio forward; benchmark has24h information for all9 analytes',
    maximum_CPU_seconds=180, maximum_wall_seconds=240, maximum_RSS_bytes=536870912,
    CPU=1, new_persistent_bytes_cap=102400,
    scope='Constant post-EGF effective regulation through48h, not inferred regulation kinetics or physiological calibration')


def need(value, message):
    if not value:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def digest(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def seal():
    return hashlib.sha256(encoded(dict(source_sha256=digest(SELF), protocol=PROTOCOL, pins=PINS))).hexdigest()


def training_targets(score):
    """This accessor never visits 48h or nontraining analyte values."""
    values = []
    for name in FIT_ANALYTES:
        need(name in score['comparisons'], 'Missing training analyte')
        value = score['comparisons'][name]['24']['observed_log2']
        need(type(value) in (int, float) and math.isfinite(value), 'Invalid training target')
        values.append(float(value))
    return values


def regulated_parameters(original, hypothesis, coordinates):
    """One shared terminal gate, optionally paired with one distinct input."""
    need(hypothesis in HYPOTHESES and len(coordinates)==(1 if hypothesis=='PKM2_only' else 2)
         and all(math.isfinite(float(x)) for x in coordinates), 'Hypothesis coordinates')
    p = dict(original)
    factor = math.exp(float(coordinates[0]))
    need(.001-1e-15 <= factor <= 1.+1e-15, 'PKM2 capacity bound')
    p['PKM2_Conc'] = original['PKM2_Conc']*factor
    f26 = 0.
    if hypothesis=='PKM2_PGAM':
        pgam = math.exp(float(coordinates[1]))
        need(1.-1e-15 <= pgam <= 8.+1e-14, 'PGAM capacity bound')
        p['PGM_Vmax'] = original['PGM_Vmax']*pgam
    elif hypothesis=='PKM2_F26BP':
        need(0. <= coordinates[1] <= 10., 'F26BP input bound')
        f26 = float(coordinates[1])*1e-6
    return p, f26


def mean_log2(run_folds):
    need(len(run_folds)==2 and all(math.isfinite(x) and x>0 for x in run_folds), 'Two positive run folds')
    return math.fsum(math.log2(x) for x in run_folds)/2


def log2_ratio(treated, control):
    need(all(math.isfinite(x) and x>0 for x in (treated, control)), 'Positive stock ratio required')
    return math.log1p((treated-control)/control)/math.log(2.) if abs(treated-control)<control/2 else math.log2(treated)-math.log2(control)


def pool_totals(names, values):
    s = dict(zip(names, values))
    return [math.fsum(float(s[n]) for n in group) for group in
            [('ATP','ADP','AMP'), ('NAD','NADH'), ('NTP','NDP'), ('Creatine','Phosphocreatine')]]


def compare(forecasts, score):
    points = {}
    for name in STOCKS:
        points[name] = {}
        for i, hour in enumerate([24, 48]):
            observed = score['comparisons'][name][str(hour)]
            prediction = forecasts[name][i]
            target = observed['observed_log2']
            carry = score['comparisons'][name]['24']['observed_log2']
            points[name][str(hour)] = dict(predicted_fold=2.**prediction, predicted_log2=prediction,
                observed_fold=2.**target, observed_log2=target, observed_run_folds=observed['observed_run_folds'],
                absolute_error_log2=abs(prediction-target), no_change_absolute_error_log2=abs(target),
                native_absolute_error_log2=abs(observed.get('model_log2',0.)-target),
                persistence_log2=carry if hour==48 else None,
                persistence_absolute_error_log2=abs(carry-target) if hour==48 else None)
    summary = {}
    groups = [('training_24h', FIT_ANALYTES, 24),
              ('heldout_analytes_24h', [n for n in STOCKS if n not in FIT_ANALYTES], 24),
              ('primary_targets_48h', FIT_ANALYTES, 48), ('all_48h', STOCKS, 48),
              ('heldout_analytes_48h', [n for n in STOCKS if n not in FIT_ANALYTES], 48),
              ('heldout_no_PEP_24h', [n for n in STOCKS if n not in (*FIT_ANALYTES,'PEP')], 24),
              ('all_no_PEP_48h', [n for n in STOCKS if n!='PEP'], 48)]
    for key, names, hour in groups:
        rows = [points[n][str(hour)] for n in names]
        summary[key] = dict(count=len(rows), mae_log2=math.fsum(r['absolute_error_log2'] for r in rows)/len(rows),
            native_mae_log2=math.fsum(r['native_absolute_error_log2'] for r in rows)/len(rows),
            no_change_mae_log2=math.fsum(r['no_change_absolute_error_log2'] for r in rows)/len(rows),
            persistence_mae_log2=math.fsum(r['persistence_absolute_error_log2'] for r in rows)/len(rows) if hour==48 else None)
    return points, summary


def simulate(np, solve, core, old_rhs, reduction, initial, parameters, f26, grade, times, context):
    """Keep all original equations; eliminate only the five proved clamps."""
    template = initial.copy()
    template[core.STATE_NAMES.index('F26BP')] = f26
    active, omitted = reduction['reduction_indices'](core.STATE_NAMES, 29)
    full = old_rhs(core, parameters, lambda seconds:0., volume=5.25e-12)
    reduced = reduction['make_reduced_rhs'](np, full, template, active, omitted, context, grade, core.STATE_NAMES)
    rtol, atol = (1e-10,1e-13) if grade=='standard' else (1e-12,1e-15)
    solution = solve(reduced, (0.,float(times[-1])), template[list(active)].copy(), method='BDF',
        t_eval=times, first_step=1e-8, rtol=rtol, atol=np.asarray([atol]*28+[1e-32])[list(active)])
    need(solution.success and np.array_equal(solution.t,times), 'Incomplete kinetic trajectory: '+solution.message)
    states = reduction['expand_state'](np, solution.y, template, active)
    need(states.shape==(29,len(times)) and np.isfinite(states).all() and (states>=0).all()
         and np.array_equal(states[:,0],template) and (states[27:]==0).all(), 'State domain or initial carry')
    rate_maps = [core.rates(dict(zip(core.STATE_NAMES,map(float,col[:27]))),parameters) for col in states.T]
    rates = np.asarray([[row[r] for r in core.RATE_NAMES] for row in rate_maps])
    totals = np.asarray([pool_totals(core.STATE_NAMES,col[:27]) for col in states.T])
    drift = float(np.max(abs(totals-totals[0])/(1e-12+1e-9*abs(totals[0]))))
    need(drift<=1., 'Conserved pool numerical drift')
    return states, rates, dict(nfev=solution.nfev,njev=solution.njev,nlu=solution.nlu,maximum_pool_scaled_drift=drift)


def fit_models(report, parent, check):
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.optimize import least_squares
    from vhcell import glycolysis_minute_reference_v1 as core

    for path in (parent['RAW'],parent['V1'],parent['V3'],parent['REVIEW'],'src/vhcell/glycolysis_minute_reference_v1.py'):
        need(digest(path)==parent['PINS'][path], 'Parent identity: '+path)
    accepted = parent['read_json'](parent['REVIEW'])
    need(accepted['passed'] and accepted['raw']['sha256']==parent['PINS'][parent['RAW']], 'Accepted no-load parent')
    old = runpy.run_path(str(ROOT/parent['V1']))
    reduction = runpy.run_path(str(ROOT/parent['V3']))
    reduction['validate_reduction'](core)
    score = json.loads((ROOT/SCORE).read_bytes())
    target = np.asarray(training_targets(score))
    nominal = core.nominal_parameters()
    names = [*core.STATE_NAMES,'PPi_accounting','protein_birth_meter']
    stock_indices = [names.index(n) for n in STOCKS]
    fit_indices = [names.index(n) for n in FIT_ANALYTES]
    controls = {}; baselines = {}
    with np.load(ROOT/parent['RAW'],allow_pickle=False) as archive:
        for grade,base in [('standard','coarse'),('tight','fine')]:
            initial = archive[base+'_baseline_states'][:,-1].copy()
            need(initial.shape==(29,) and np.isfinite(initial).all() and (initial>=0).all() and
                 (initial[27:]==0).all(), 'Accepted no-load baseline')
            baselines[grade] = initial
            controls[grade] = simulate(np,solve_ivp,core,old['continuous_rhs'],reduction,initial,nominal,0.,grade,np.asarray(TIMES),report)
            need(max(parent['metabolic_error'](np,controls[grade][0][:,-2],archive[base+'_zero_states'][:,-1]))<=1., 'No-load anchor')
    report.update(state_names=names,rate_names=list(core.RATE_NAMES),state_units=['M']*28+['mol'],
        nominal_parameters_sha256=hashlib.sha256(encoded(nominal)).hexdigest(),
        fit_target_log2=target.tolist(),baseline_source_raw_sha256=parent['PINS'][parent['RAW']],
        controls={},models={},fit_residual_evaluations=0)
    trace_digest=hashlib.sha256()
    def record_fit(value):
        trace_digest.update(encoded(value))
        report['fit_residual_evaluations']+=1
        report['fit_residual_evaluations_sha256']=trace_digest.hexdigest()
    for grade,(states,rates,metrics) in controls.items():
        report['controls'][grade]=dict(states=states.T.tolist(),rates_M_per_min=rates.tolist(),**metrics)
    for hypothesis in HYPOTHESES:
        check(); fitted=[]
        lower=[math.log(.001)] + ([] if hypothesis=='PKM2_only' else [0.])
        upper=[0.] + ([] if hypothesis=='PKM2_only' else [math.log(8.) if hypothesis=='PKM2_PGAM' else 10.])
        def objective(x):
            check(); p,f26=regulated_parameters(nominal,hypothesis,x)
            try:
                states,_,_=simulate(np,solve_ivp,core,old['continuous_rhs'],reduction,baselines['standard'],p,f26,
                    'standard',np.asarray([0.,1440.]),report)
                predicted=np.asarray([log2_ratio(float(states[j,-1]),float(controls['standard'][0][j,-2])) for j in fit_indices])
                residual=predicted-target
                record_fit([hypothesis,list(map(float,x)),residual.tolist()])
                return residual
            except ValueError as error:
                # A failed domain/solve is an infeasible candidate, never repaired.
                record_fit([hypothesis,list(map(float,x)),dict(failure=str(error)[:120])])
                raise
        for start in PROTOCOL['starts'][hypothesis]:
            x=[math.log(start[0])]+([] if len(start)==1 else [math.log(start[1]) if hypothesis=='PKM2_PGAM' else start[1]])
            try:
                fit=least_squares(objective,x,bounds=(lower,upper),max_nfev=25,
                                  diff_step=1e-3,ftol=1e-8,xtol=1e-8,gtol=1e-8)
                fitted.append(dict(x=fit.x.tolist(),sum_squared_log2=float(np.dot(fit.fun,fit.fun)),
                    residual_log2=fit.fun.tolist(),nfev=fit.nfev,success=bool(fit.success),message=fit.message,
                    jacobian=fit.jac.tolist(),singular_values=np.linalg.svd(fit.jac,compute_uv=False).tolist()))
            except ValueError as error:
                fitted.append(dict(start=start,failure=str(error)[:180]))
        valid=[f for f in fitted if 'x' in f]
        if not valid:
            report['models'][hypothesis]=dict(fits=fitted,passed=False)
            continue
        best=min(valid,key=lambda f:f['sum_squared_log2']); p,f26=regulated_parameters(nominal,hypothesis,best['x'])
        model=dict(fits=fitted,best_fit=best,parameter_count=len(best['x']),passed=False,
            fitted_parameters=dict(PKM2_effective_capacity_fraction=math.exp(best['x'][0]),
                PGAM_capacity_multiplier=p['PGM_Vmax']/nominal['PGM_Vmax'],F26BP_input_uM=f26*1e6),cases={})
        report['models'][hypothesis]=model
        for grade in ['standard','tight']:
            states,rates,metrics=simulate(np,solve_ivp,core,old['continuous_rhs'],reduction,baselines[grade],p,f26,grade,np.asarray(TIMES),model)
            model['cases'][grade]=dict(states=states.T.tolist(),rates_M_per_min=rates.tolist(),**metrics)
        a,b=(np.asarray(model['cases'][g]['states']).T for g in ['tight','standard'])
        error=parent['metabolic_error'](np,a,b)
        model['maximum_state_meter_scaled_error']=error
        forecasts={name:[log2_ratio(float(a[j,t]),float(controls['tight'][0][j,t])) for t in [-2,-1]]
                   for name,j in zip(STOCKS,stock_indices)}
        model['forecasts_log2']=forecasts
        points,model['summaries']=compare(forecasts,score)
        # Observation/benchmark values are input-bound and shared by all models;
        # retain their 18 values once instead of repeating the same tables.
        if 'observations_and_benchmarks' not in report:
            report['observations_and_benchmarks']={name:{hour:{key:value for key,value in point.items()
                if key not in ('predicted_fold','predicted_log2','absolute_error_log2')}
                for hour,point in rows.items()} for name,rows in points.items()}
        model['absolute_error_log2']={name:[points[name][str(hour)]['absolute_error_log2']
                                           for hour in (24,48)] for name in STOCKS}
        tightlog=np.asarray([[log2_ratio(float(a[j,t]),float(controls['tight'][0][j,t])) for t in [-2,-1]] for j in stock_indices])
        standardlog=np.asarray([[log2_ratio(float(b[j,t]),float(controls['standard'][0][j,t])) for t in [-2,-1]] for j in stock_indices])
        model['maximum_log2_precision_spread']=float(np.max(abs(tightlog-standardlog)))
        model['passed']=max(error)<=1.
        check()
    valid=[(n,m) for n,m in report['models'].items() if m.get('passed')]
    need(valid, 'No numerically qualified hypotheses')
    minimum=min(m['best_fit']['sum_squared_log2'] for _,m in valid)
    shortlist=[(n,m) for n,m in valid if m['best_fit']['sum_squared_log2']<=minimum+1e-5]
    report['selected_by_24h_only']=min(shortlist,key=lambda pair:pair[1]['parameter_count'])[0]
    need(nominal==core.nominal_parameters(), 'Nominal parameters mutated')
    for path in (parent['RAW'],parent['V1'],parent['V3'],parent['REVIEW'],'src/vhcell/glycolysis_minute_reference_v1.py'):
        need(digest(path)==parent['PINS'][path], 'Parent changed: '+path)


def run(frozen):
    need(sys.platform=='linux' and os.sched_getaffinity(0)=={1} and frozen==seal(), 'Frozen CPU1 run required')
    need(not (ROOT/OUTPUT).exists(), 'Fresh output required')
    for path,expected in PINS.items(): need(digest(path)==expected,'Input identity: '+path)
    start=time.monotonic()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(180,181))
    def check(*unused):
        usage=resource.getrusage(resource.RUSAGE_SELF)
        need(time.monotonic()-start<240 and usage.ru_maxrss*1024<536870912,'Bounded CPU1 job')
        need(os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize>=1073741824,'Filesystem floor')
    signal.signal(signal.SIGALRM,check);signal.setitimer(signal.ITIMER_REAL,5,5)
    report=dict(schema='egf_glycolysis_regulation_v1',passed=False,protocol=PROTOCOL,
        source_sha256=digest(SELF),frozen_protocol_sha256=frozen,input_sha256=PINS,
        prior_publication_failure=dict(source_sha256='fc9e9faa8f28ea54551cb5ae0821e2dfe2befcac7356650095d1c503d5de6eb2',
            frozen_protocol_sha256='64cc5347d123696a763200fd2bd36940bbc6a6310c7ca25139b4b714549e5bc8',
            code='Complete publication cap',numeric_results_persisted=False,fit_rules_changed=False),
        minutes=TIMES,stock_order=STOCKS,retrospective=True,defaults_modified=False,
        control='Same no-load kinetic model, unchanged parameters; no DUSP6-only demand difference',
        experimental_units='Whole-cell abundance per protein; model cytosolic concentrations assumed proportional for comparison')
    try:
        sys.path.insert(0,str(ROOT/'src'))
        parent=runpy.run_path(str(ROOT/FORECAST));fit_models(report,parent,check)
        for path,expected in PINS.items():need(digest(path)==expected,'Final input identity: '+path)
        need(frozen==seal(),'Source changed');check();report['passed']=True
    except Exception as error:
        report['failure']=dict(type=type(error).__name__,message=str(error)[:300])
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    usage=resource.getrusage(resource.RUSAGE_SELF)
    report['resources']=dict(wall_seconds=time.monotonic()-start,CPU_seconds=usage.ru_utime+usage.ru_stime,
                             maximum_RSS_bytes=usage.ru_maxrss*1024)
    payload=encoded(report)
    if len(payload)+sum((ROOT/n).stat().st_size for n in (SELF,TEST))+8192>102400:
        payload=encoded(dict(schema=report['schema'],passed=False,failure='Complete publication cap',
            candidate_bytes=len(payload),candidate_sha256=hashlib.sha256(payload).hexdigest(),
            source_sha256=report['source_sha256'],frozen_protocol_sha256=frozen))
        report['passed']=False
    with (ROOT/OUTPUT).open('xb') as stream:need(stream.write(payload)==len(payload),'Complete result write')
    return report['passed']


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--run':raise SystemExit(0 if run(sys.argv[2]) else 1)
    print(json.dumps(dict(protocol=PROTOCOL,sha256=seal()),sort_keys=True))
