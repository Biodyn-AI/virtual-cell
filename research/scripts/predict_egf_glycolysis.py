"""RAM-only matched EGF/vehicle glycolysis forecast, driven by native DUSP6 translation."""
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
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/predict_egf_glycolysis.py'
TEST = 'tests/test_predict_egf_glycolysis.py'
OUTPUT = 'results/egf_glycolysis_prediction.json'
NATIVE = 'scripts/predict_dusp6_gse282654.py'
V1 = 'scripts/run_dusp6_continuous_metabolism_v1.py'
V3 = 'scripts/run_dusp6_atp_contrast_ledger_v3.py'
RAW = 'runs/dusp6_atp_contrast_ledger_v3/raw.npz'
REVIEW = 'results/dusp6_atp_contrast_ledger_saved_review_v3.json'
RNA24 = 'results/gse282654_dusp6_prediction.json'
RNA48 = 'results/gse282654_erk_prediction.json'
PINS = {
    NATIVE: '0bd2d554756e78f03b96eb86ba94c9b8a3b5135379ad0736512c32853d5cec7d',
    V1: 'c7c4c8a502bd00687ab57230053f537ac80fab02f15849db584d47fc7d90ff28',
    V3: 'e48d22b9929561101ee81aba939dac7bbe08a49cef083703333e873ab8b1b013',
    RAW: 'c963f315d94476d04eeabd91d51d73573222fd982a2f2ee75cff3fb9a5f5a1a6',
    REVIEW: 'c548bbeb350c9f4309189b1625c4946910c8deb2e5c86e64014877e415e649bc',
    RNA24: '5039252a85881bd45917f2e7aa81664eeabd718aaa0063ed48c44e45d9d05380',
    RNA48: '866350b3f364a2b292bde84bd25be32aeafc03cdc0ad02599a9f35e52ba1f133',
    'src/vhcell/projected_birth_forcing.py': '019477f18eb20b6ca8ce1025f23cad06ec326cafb5fd408cf9b29fef6ff69afb',
    'src/vhcell/glycolysis_minute_reference_v1.py': 'a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653',
}
PRECISIONS = {'standard': (1e-7, 1e-10, 1e-13, 'coarse'),
              'tight': (1e-9, 1e-12, 1e-15, 'fine')}
PROTOCOL = dict(doses_nM=[0., 1., 1.56], hours={0.: [24,48],1.: [24],1.56: [24,48]},
                precisions=PRECISIONS, primary='tight', target_volume_L=5.25e-12,
                source_nM_atol=1e-12, meter_mol_atol=1e-32, metabolic_first_step_min=1e-8,
                comparison_relative=1e-5, absolute_nM=1e-9, absolute_M=1e-10,
                absolute_meter_mol=1e-26, pins=PINS,
                scope='1.56 nM bolus conditional on 10 ng/mL EGF; native starting state, '
                      'medium and starvation uncalibrated; one-way 381-aa DUSP6 translation demand')


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()


def sha(body):
    return hashlib.sha256(body).hexdigest()


def seal():
    return sha(encoded(dict(protocol=PROTOCOL, runner=sha((ROOT/SELF).read_bytes()))))


def logratio(treated, vehicle):
    need(all(math.isfinite(x) and x >= 0 for x in (treated, vehicle)), 'Nonfinite or negative stock')
    if treated == vehicle == 0:
        return None
    need(min(treated, vehicle) > 0, 'One-sided zero has no finite log ratio')
    # Subtract first so a very small perturbation of a positive stock retains its sign.
    if abs(treated-vehicle) < vehicle/2:
        return math.log1p((treated-vehicle)/vehicle)/math.log(2.)
    return math.log2(treated)-math.log2(vehicle)


def forecast_stocks(names, cases):
    paired = {(c['dose_nM'],c['precision']): c for c in cases if c['dose_nM'] != 1.}
    need(len(paired)==4 and all(c['hours']==[24,48] for c in paired.values()),'Complete paired grid')
    forecasts = {}
    for index, name in enumerate(names):
        by_grade = {}
        for grade in PRECISIONS:
            e, p = (paired[d,grade]['states'] for d in (1.56,0.))
            by_grade[grade] = [logratio(x[index],y[index]) for x,y in zip(e,p)]
        tight, standard = by_grade['tight'], by_grade['standard']
        need(all((a is None)==(b is None) for a,b in zip(tight,standard)),'Precision-specific zero')
        forecasts[name] = dict(tight_log2_EGF_over_vehicle=tight, standard_log2_EGF_over_vehicle=standard,
                               abs_standard_tight_spread_log2=[None if a is None else abs(a-b) for a,b in zip(tight,standard)])
    return forecasts


def scaled(np, a, b, absolute):
    need(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'Endpoint shape or finite failure')
    return float(np.max(np.abs(a-b)/(absolute+1e-5*np.maximum(np.abs(a),np.abs(b)))))


def metabolic_error(np, a, b):
    need(a.shape[0]==29,'Expected 28 M coordinates and one mol meter')
    return scaled(np,a[:28],b[:28],1e-10), scaled(np,a[28],b[28],1e-26)


def birth_curve(dense, m_index, e_index, law, constants, duration):
    def rate(seconds):
        need(0. <= seconds <= duration, 'Dense source extrapolation')
        state = dense(seconds)
        return law(float(state[m_index]),float(state[e_index]),**constants)
    return rate


def read_json(file):
    return json.loads((ROOT/file).read_bytes())


def run_cases(np, solve, result, native, coupling, reduction, check):
    from vhcell import glycolysis_minute_reference_v1 as core
    from vhcell.projected_birth_forcing import native_birth_rate
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS, BoundedSparseJacobian

    review = read_json(REVIEW)
    need(review['passed'] and review['raw']['sha256']==PINS[RAW], 'V3 verified parent')
    old24, old48 = read_json(RNA24), read_json(RNA48)
    need(old24['passed'] and old48['passed'] and old48['time_hours'][-2:]==[24,48], 'RNA references')
    anchor24 = {(r['dose_nM'],r['precision']):r['m_DUSP6_nM'][-1] for r in old24['cases']}
    anchor48 = {(r['dose_nM'],r['precision']):r['m_DUSP6_nM'][-1] for r in old48['cases']}
    source = (ROOT/native['SOURCE']).read_text()
    xml = ET.fromstring(source)
    volumes = {e.get('id'):float(e.get('size')) for e in xml.iterfind('.//{*}compartment')}
    species = {e.get('id'):e.get('compartment') for e in xml.iterfind('.//{*}species')}
    params = {e.get('id'):float(e.get('value')) for e in xml.iterfind('.//{*}parameter')}
    constants = dict(kappa=params['k94_1'], Km=params['k94_2'], source_volume=volumes['Cytoplasm'],
                     concentration_unit='nM', clock_unit='source_second', provenance='native SPARCED vTL92')
    need(species['m_DUSP6']==species['EIF4E']=='Cytoplasm','Translation source compartment')
    result.update(translation_constants=constants, stock_names=list(core.STATE_NAMES), time_hours=[24,48],
                  state_units=['M']*28+['mol'], state_names=[*core.STATE_NAMES,'PPi_accounting','protein_birth_meter'])
    reduction['validate_reduction'](core)
    active, omitted = reduction['reduction_indices'](tuple(core.STATE_NAMES),29)
    parameters = core.nominal_parameters()
    with np.load(ROOT/RAW,allow_pickle=False) as parent:
        for dose, hours in PROTOCOL['hours'].items():
            requested = {name:dose if name=='E' else 0. for name in LIGANDS}
            rhs = ConcentrationRHS(source,requested)
            need(len(rhs.species)==len(set(rhs.species))==1196,'1196 native coordinates')
            native['verify_ligands'](requested,{n:float(rhs.initial_state[rhs.species.index(n)]) for n in LIGANDS},
                                     {n:volumes[species[n]] for n in LIGANDS})
            times = np.asarray(hours,dtype=float)*3600.
            m, e = (rhs.species.index(name) for name in ('m_DUSP6','EIF4E'))
            for grade,(native_rtol,rtol,atol,base) in PRECISIONS.items():
                case = dict(dose_nM=dose,precision=grade,hours=hours)
                result['cases'].append(case)
                source_sol = solve(rhs,(0.,times[-1]),rhs.initial_state.copy(),t_eval=times,method='BDF',
                                   dense_output=True,jac=BoundedSparseJacobian(rhs),rtol=native_rtol,atol=1e-12)
                need(source_sol.success and source_sol.y.shape==(1196,len(times)) and
                     np.array_equal(source_sol.t,times) and np.isfinite(source_sol.y).all(),'Native solve')
                native_endpoints = source_sol.y
                if grade=='standard':
                    standard_native = native_endpoints.copy()
                else:
                    case['native_1196_precision_scaled_error'] = scaled(np,native_endpoints,standard_native,1e-9)
                    score = np.abs(native_endpoints-standard_native)/(1e-9+1e-5*np.maximum(
                        np.abs(native_endpoints),np.abs(standard_native)))
                    row,col = np.unravel_index(np.argmax(score),score.shape)
                    case['native_precision_worst'] = dict(species=rhs.species[row],hours=hours[col],
                        standard_nM=float(standard_native[row,col]),tight_nM=float(native_endpoints[row,col]))
                case['native_m_DUSP6_nM'] = native_endpoints[m].tolist()
                anchors = [anchor24[dose,grade]] + ([anchor48[dose,grade]] if len(hours)==2 else [])
                case['RNA_anchor_scaled_error'] = scaled(np,native_endpoints[m],np.asarray(anchors),1e-9)
                case['native_nfev'] = source_sol.nfev
                curve = birth_curve(source_sol.sol,m,e,native_birth_rate,constants,times[-1])
                full_rhs = coupling['continuous_rhs'](core,parameters,curve,volume=PROTOCOL['target_volume_L'])
                initial = parent[base+'_baseline_states'][:,-1].copy()
                need(initial.shape==(29,) and np.isfinite(initial).all() and np.all(initial>=0),'V3 initial stock')
                reduced_rhs = reduction['make_reduced_rhs'](np,full_rhs,initial,active,omitted,case,grade,core.STATE_NAMES)
                tolerance = np.array([atol]*28+[1e-32])[list(active)]
                solution = solve(reduced_rhs,(0.,times[-1]/60.),initial[list(active)],t_eval=times/60.,
                                 method='BDF',first_step=1e-8,rtol=rtol,atol=tolerance)
                need(solution.success and np.array_equal(solution.t,times/60.), 'Metabolic solve: '+solution.message)
                states = reduction['expand_state'](np,solution.y,initial,active)
                need(states.shape==(29,len(hours)) and np.isfinite(states).all() and np.all(states>=0),'Metabolic stock domain')
                case.update(states=states.T.tolist(),metabolic_nfev=solution.nfev)
                if grade=='standard':
                    standard_states = states.copy()
                else:
                    case['metabolic_precision_scaled_stock_meter'] = metabolic_error(np,states,standard_states)
                if dose in (0.,1.):
                    tag = 'no_EGF' if dose==0. else 'EGF_1nM'
                    tag += '_tight' if grade=='tight' else ''
                    prior = parent[base+'_'+tag+'_states']
                    prior_times = parent[base+'_'+tag+'_times']
                    need(prior.shape==(66,10) and prior_times[-1]==1440.,'V3 loaded coordinates and minutes')
                    case['V3_24h_scaled_stock_meter'] = metabolic_error(np,states[:,0],prior[:29,-1])
                print(f'Finished {dose:g} nM {grade}',file=sys.stderr,flush=True)
                # Drop the dense interpolants before the next 1196-state solve.
                del source_sol, curve, full_rhs, reduced_rhs
                check()
    result['forecast'] = forecast_stocks(core.STATE_NAMES,result['cases'])
    errors = []
    for case in result['cases']:
        errors.extend([case['RNA_anchor_scaled_error'],case.get('native_1196_precision_scaled_error',0.)])
        errors.extend(case.get('metabolic_precision_scaled_stock_meter',[]))
        errors.extend(case.get('V3_24h_scaled_stock_meter',[]))
    result['maximum_scaled_error'] = max(errors)
    need(max(errors)<=1.,'Registered convergence or anchor failed')


def run(frozen):
    need(seal()==frozen and sys.platform=='linux' and os.sched_getaffinity(0)=={0},'Linux CPU0 and frozen digest')
    need(os.environ.get('TMPDIR')=='/dev/shm' and not (ROOT/OUTPUT).exists(),'RAM temp and fresh destination required')
    need(sha((ROOT/NATIVE).read_bytes())==PINS[NATIVE],'Native helper checksum')
    native = runpy.run_path(str(ROOT/NATIVE))
    start = time.monotonic()
    check = lambda: native['resource_check'](start)
    native['resource_check'](start,pre=True)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_CPU,(420,421))
    signal.signal(signal.SIGALRM,lambda *_:check())
    signal.setitimer(signal.ITIMER_REAL,5,5)
    result = dict(passed=False, frozen_protocol_sha256=frozen, cases=[], experimental_metabolomics_values_read=0,
                  parameter_fit=False,target_volume_L=PROTOCOL['target_volume_L'], measurement_scope=PROTOCOL['scope'])
    try:
        pins = {**PINS,**native['PINS']}
        for path,digest in pins.items():
            need(sha((ROOT/path).read_bytes())==digest,'Input identity '+path)
        sys.path.insert(0,str(ROOT/'src'))
        import numpy as np
        from scipy.integrate import solve_ivp
        run_cases(np,solve_ivp,result,native,runpy.run_path(str(ROOT/V1)),runpy.run_path(str(ROOT/V3)),check)
        for path,digest in pins.items():
            need(sha((ROOT/path).read_bytes())==digest,'Final input identity '+path)
        need(frozen==seal(),'Runner changed')
        result['passed']=True
    except Exception as error:
        result['failure'] = dict(type=type(error).__name__,message=str(error)[:400])
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    try:
        result['resources']=check()
    except ValueError as error:
        result.update(passed=False,resource_failure=str(error))
    body = encoded(result)
    need(sum((ROOT/p).stat().st_size for p in (SELF,TEST))+len(body)<=45*1024,'45KiB work cap')
    with (ROOT/OUTPUT).open('xb') as output:
        need(output.write(body)==len(body),'Incomplete result')
    return result['passed']


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--run':
        raise SystemExit(0 if run(sys.argv[2]) else 1)
    print(json.dumps(dict(protocol=PROTOCOL,sha256=seal()),sort_keys=True))
