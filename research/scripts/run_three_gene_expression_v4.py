"""Six source-owned birth observations; native SPARCED equations remain intact."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
from fractions import Fraction
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import libsbml
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from vhcell.expression_events import NativeBirthEvents
from vhcell.spry2_integration import simulate_spry2_events
from vhcell.signaling import LIGANDS
from vhcell.three_gene_expression import EVENTS,TIMES,CONDITION_NAMES,RETAINED_STATES,SPRY2_FORMS,audit_pool,transcription_off,pack_records,raw_size
from run_dusp6_expression import convergence,closed_RNA,source_rate_replay_error
from audit_pten_pool import check_pool

SOURCE='data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
NATIVE_SHA='b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
STRICT_INPUTS=('m_PTEN','m_DUSP6','m_SPRY2','ag_PTEN','ag_DUSP6','ag_SPRY2','ig_SPRY2','EIF4E','ppERKnuc','pRSKnuc')
FIXED_PINS={'models/three_gene_expression_v3.json':'f71a85b92dbdbbb2d1ce0c0828c1061df80b92a04cd7b5b82d3ca8033f6ee5f8',
 'results/three_gene_expression_v3_preservation.json':'d7d80c04da31312c0158b9d451b65f55ae8ff8c2fddbaa549f1a5525603fb84d',
 'models/three_gene_expression_v2.json':'df9a4205d077590057ac50f3675584036337caa78513b8040b434dc1492bf8f2',
 'runs/three_gene_expression_v2_exit.json':'7e7e10468f197c67804e44d108db3ffb601f4cf5d5a6a8af97a4b8d1f9336e54',
 'runs/three_gene_expression_v2/raw.npz':'0f790d2fa901467b19d341fba5ed2ca4eea6300132441bab1df31779d6a5c912',SOURCE:NATIVE_SHA,'results/resource_budget_phase_v17.json':'c62166ca1f5378a8cc27af0c1e08c6995c23e52db64967cd7ec000018d9afc6d',
 'results/spry2_reference_encoding_v1.json':'27c9a1fc28e0cf8edc1f6a291b49c48864874d5d280527c8a6de1e142dc7d304',
 'models/three_gene_expression_v1.json':'d2d78f770ea22377b1dede894a5a1fd54b24903569e8e2e44e58c83b9b18bcd0',
 'runs/three_gene_expression_v1/summary.json':'7232707d67086382797e831340e07756e72d1277e3a6d7476047809614703028',
 'results/three_gene_expression_preservation_v1.json':'49bc969299557ffb6d8894431e337bc12debcb74d92589b8d6cf0278ce185bf1'}
INPUTS=('models/three_gene_expression_v3.json','results/three_gene_expression_v3_preservation.json','models/three_gene_expression_v2.json','runs/three_gene_expression_v2_exit.json','runs/three_gene_expression_v2/raw.npz','models/three_gene_expression_v1.json','runs/three_gene_expression_v1/summary.json',
 'results/three_gene_expression_preservation_v1.json',SOURCE,'src/vhcell/__init__.py','src/vhcell/three_gene_expression.py','tests/test_three_gene_expression.py',
 'scripts/run_three_gene_expression_v4.py','tests/test_three_gene_expression_v4.py','src/vhcell/expression_events.py',
 'src/vhcell/expression_amounts.py','src/vhcell/signaling_sparse.py','src/vhcell/signaling.py','scripts/run_python.py',
 'scripts/run_dusp6_expression.py','scripts/audit_pten_transcription.py','scripts/audit_pten_pool.py','requirements.lock.txt',
 'models/dusp6_expression_protocol_v2.json','results/spry2_reference_encoding_v1.json',
 'results/spry2_encoding_saved_independent_review_v1.json','results/dusp6_reference_encoding.json',
 'results/pten_sequence_compatibility_v2.json','results/resource_budget_phase_v17.json',
 'src/vhcell/spry2_integration.py','tests/test_spry2_integration.py',
 'scripts/launch_three_gene_expression_v4.py','scripts/supervise_lm_payloads.py',
 'runs/dusp6_expression_v2/manifest.json','runs/dusp6_expression_v2/summary.json',
 'runs/dusp6_expression_v2/no_EGF.npz','runs/dusp6_expression_v2/EGF_1nM.npz','runs/dusp6_expression_v2/EGF_1nM_tight.npz')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def event_records():return [asdict(e) for e in EVENTS]
def conditions():
    return [{'name':name,'EGF_initial_nM':0 if name.startswith('no_') else 1,
        'transcription_off':'TCoff' in name,'rtol':1e-9 if name.endswith('_tight') else 1e-7} for name in CONDITION_NAMES]


def require_plan(plan):
    if (plan.get('schema')!='three_gene_expression_v4' or plan.get('status')!='FROZEN'
            or plan.get('run_directory')!='runs/three_gene_expression_v4' or plan.get('source')!=SOURCE
            or plan.get('times')!=list(TIMES) or plan.get('events')!=event_records()
            or plan.get('conditions')!=conditions() or plan.get('retained_states')!=list(RETAINED_STATES)
            or plan.get('raw_bytes')!=raw_size() or plan.get('maximum_code_bytes')!=131072
            or plan.get('criteria',{}).get('strict_source_inputs')!=list(STRICT_INPUTS)
            or plan.get('criteria',{}).get('SPRY2_aggregate_minimum_nM')!=0.
            or plan.get('maximum_raw_bytes')!=32768 or plan.get('numerics',{}).get('m_SPRY2_native_atol_nM')!=1e-18
            or plan.get('numerics',{}).get('other_native_atol_nM')!=1e-12 or set(plan.get('input_sha256',{}))!=set(INPUTS)):
        raise ValueError('Exact frozen schema/source/owners/grid/retention/budget/input set required')


def authenticate(plan):
    for name,expected in plan['input_sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError('Changed input '+name)
    if any(plan['input_sha256'][n]!=h for n,h in FIXED_PINS.items()):raise ValueError('Required source/resource/reference pin changed')


def reference_indices(reference_times,requested):
    reference_times=np.asarray(reference_times);requested=np.asarray(requested)
    if (reference_times.ndim!=1 or requested.ndim!=1 or not np.all(np.diff(reference_times)>0)
            or not np.all(np.diff(requested)>0)):raise ValueError('Ordered identity-bound time grids required')
    indices=np.searchsorted(reference_times,requested)
    if np.any(indices>=len(reference_times)) or not np.array_equal(reference_times[indices],requested):
        raise ValueError('Only exact retained reference times are allowed')
    return indices


def capture(trace):
    if (not np.array_equal(trace['times'],TIMES) or trace['events']!=EVENTS
            or len(set(trace['species']))!=len(trace['species'])):raise ValueError('Returned identities changed')
    indices=[trace['species'].index(s) for s in RETAINED_STATES]
    return {'states':np.asarray(trace['native_concentrations'])[:,indices].copy(),
        'births':np.asarray(trace['cumulative_birth_mol']).copy(),'rates':np.asarray(trace['birth_rate_mol_s']).copy()}


def outward(value):
    number=float(value)
    return float(np.nextafter(number,np.inf)) if Fraction.from_float(number)<value else number


def prepare(path):
    """Static XML/reference preparation only: no native engine or rate call."""
    destination=ROOT/path
    if destination.exists():raise ValueError('Preserve prior preparation')
    pins={name:digest(ROOT/name) for name in INPUTS}
    if any(pins[n]!=h for n,h in FIXED_PINS.items()):raise ValueError('Required source/resource/reference pin changed')
    source=(ROOT/SOURCE).read_text();pool=audit_pool(source);candidate,control=transcription_off(source)
    if audit_pool(candidate)!=pool:raise ValueError('Transcription control altered the protein inventory')
    document=libsbml.readSBMLFromString(source);model=document.getModel()
    f=lambda value:Fraction.from_float(float(value))
    parameter=lambda name:f(model.getParameter(name).getValue())
    initial=lambda name:f(model.getSpecies(name).getInitialConcentration())
    volume=f(pool['volume_litre']);active=initial('ag_SPRY2');total=active+initial('ig_SPRY2')
    active_bound=max(active,total*parameter('k2506')/(parameter('k2506')+parameter('k2647')))
    birth=(parameter('k2788_1')+parameter('k2788_2'))*active_bound
    RNA_bound=max(initial('m_SPRY2'),birth/parameter('k2929'))
    old=json.loads((ROOT/'models/dusp6_expression_protocol_v2.json').read_text())
    ceilings=dict(old['birth_rate_ceiling_mol_s'])
    ceilings.update(SPRY2_RNA=outward(birth*volume*f(1e-9)),
        SPRY2_protein=outward(parameter('k70_1')*RNA_bound*volume*f(1e-9)))
    positive_tail=float(initial('m_SPRY2'))*math.exp(-float(parameter('k2929'))*TIMES[-1])
    if 1e-18>positive_tail/1000:raise ValueError('RNA absolute tolerance does not resolve proven positive tail')
    plan={'schema':'three_gene_expression_v4','status':'DRAFT','registered_UTC':datetime.now(timezone.utc).isoformat(),
        'source':SOURCE,'run_directory':'runs/three_gene_expression_v4','input_sha256':pins,'times':list(TIMES),
        'events':event_records(),'conditions':conditions(),'retained_states':list(RETAINED_STATES),'raw_bytes':raw_size(),
        'maximum_code_bytes':131072,'maximum_raw_bytes':32768,
        'numerics':{'m_SPRY2_native_atol_nM':1e-18,'other_native_atol_nM':1e-12,
            'SPRY2_positive_TCoff_tail_nM':positive_tail,'atol_maximum_fraction_of_tail':.001,
            'method':'Unchanged native RHS/amount map/Jacobian and BDF; only one absolute tolerance lowered across all6cases.'},
        'outcome_informed_revision':{'failed_v1_protocol_sha256':'d2d78f770ea22377b1dede894a5a1fd54b24903569e8e2e44e58c83b9b18bcd0',
            'failed_v1_summary_sha256':'7232707d67086382797e831340e07756e72d1277e3a6d7476047809614703028',
            'scope':'Only strict source-law inputs and aggregate Sp require nonnegative values; signed component values retained. V1 remains failed.'},'SPRY2_pool':pool,'control':control,
        'birth_rate_ceiling_mol_s':ceilings,'SPRY2_bound_proof':{'active_max_nM':outward(active_bound),
            'RNA_max_nM':outward(RNA_bound),'closed_effective_promoter_pair':['vGac68','vGin68'],
            'Hill':'x=(ppERKnuc/65)^4,y=(pRSKnuc/20)^4;0<=(x+y)/(1+x+y)<=1 on nonnegative inputs',
            'basis':'Exact fractions of source float constants, outward rounded; no promoter-clock or physical-count correction.'},
        'criteria':{'all_native_states':'1e-6nM+0.005relative','six_counters':'1e-26mol+1e-5relative',
            'source_rate_replay':'1e-40mol/s+1e-12relative','source_balance_RHS':'1e-40mol/s+1e-12grossrelative',
            'RNA_analytic':'1e-12nM+1e-6relative','pool_or_integral':'1e-26mol+1e-6relative',
            'native_state_floor_nM':-1e-9,'strict_source_inputs':list(STRICT_INPUTS),'SPRY2_aggregate_minimum_nM':0.,
            'component_policy':'All1196 states retain ordinary floor-1e-9; signed Sp forms reported, not clipped or declared exactly nonnegative.',
            'TCoff':'Exact zero new SPRY2 RNA counter/rates; initial RNA decays analytically; positive protein continuation.'},
        'limits':{'child_wall_seconds':480,'whole_wall_seconds':510,'CPU_seconds':420,'RSS_bytes':2684354560,
            'MemAvailable_min_bytes':6442450944,'project_cap_bytes':1073741824,'rolling_reserve_bytes':1310720,'free_min_bytes':1073741824},
        'scope':'Six observation-only gross births, no resource solve/feedback or cell-isoform inference. Full1196-state checks stay inRAM; saved replay covers43selected states only.',
        'return_preservation':'Only returned arrays are observable. Existing adapter can reject internal partial solutions before returning; these are not recoverable here.'}
    if any(digest(ROOT/name)!=value for name,value in pins.items()):raise ValueError('Preparation input changed')
    body=(json.dumps(plan,separators=(',',':'))+'\n').encode()
    with destination.open('xb') as stream:stream.write(body)
    print(json.dumps({'draft':str(path),'bytes':len(body),'sha256':digest(destination),'raw_bytes':raw_size()}))


def domain_diagnostics(values,names):
    """Common-linear aggregate balance does not require nonnegative components."""
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or values.shape[1]!=len(names) or len(set(names))!=len(names) or not np.all(np.isfinite(values)):
        raise ValueError('Finite states with unique complete identities required')
    if np.min(values)<-1e-9:raise ValueError('Unchanged ordinary native state floor violated')
    actual=values[:,[names.index(s) for s in STRICT_INPUTS]]
    if np.any(actual<0):raise ValueError('Actual source birth-law input is negative')
    forms=values[:,[names.index(s) for s in SPRY2_FORMS]]
    aggregate=forms.sum(axis=1)
    if np.any(aggregate<0):raise ValueError('SPRY2 aggregate stock is negative')
    return {'minimum_native_nM':float(np.min(values)),'minimum_actual_input_nM':float(np.min(actual)),
        'SPRY2_component_minimum_nM':float(np.min(forms)),'SPRY2_negative_component_cells':int(np.count_nonzero(forms<0)),
        'SPRY2_aggregate_minimum_nM':float(np.min(aggregate)), 'individual_SPRY2_forms_exactly_nonnegative':bool(np.all(forms>=0))}


def assess(trace,observer,source_model,plan,case):
    states=trace['native_concentrations'];names=trace['species'];births=trace['cumulative_birth_mol'];rates=trace['birth_rate_mol_s']
    if (states.shape!=(10,1202) or rates.shape!=(10,6) or births.shape!=(10,6)
            or not np.all(np.isfinite(states)) or not np.all(np.isfinite(births)) or not np.all(np.isfinite(rates))
            or np.min(states[:,:1196])<-1e-9):raise ValueError('Finite full1196-state/six-counter contract failed')
    retained=states[:,[names.index(s) for s in RETAINED_STATES]]
    domains=domain_diagnostics(states[:,:1196],names[:1196])
    factor=trace['volume_litre']*1e-9;counter_map=float(np.max(abs(states[:,-6:]*factor-births)/(1e-40+1e-13*abs(births))))
    rr=observer.base.roadrunner;order=list(rr.model.getFloatingSpeciesIds());indices=[names.index(s) for s in order]
    rxnames=list(rr.model.getReactionIds());owners=[rxnames.index(e.reaction) for e in EVENTS];replayed=[];balance=0.
    pool=states[:,[names.index(s) for s in SPRY2_FORMS]].sum(axis=1)*factor
    pool_indices=[order.index(s) for s in SPRY2_FORMS];decay=plan['SPRY2_pool']['common_decay']
    for t,state,stock in zip(TIMES,states,pool):
        native=state[indices];derivative=observer.base(t,native)
        replayed.append(np.asarray(rr.model.getReactionRates(),float)[owners]*1e-9)
        direct=float(sum(derivative[i] for i in pool_indices))*factor;expected=replayed[-1][5]-decay*stock
        balance=max(balance,abs(direct-expected)/(1e-40+1e-12*(abs(replayed[-1][5])+abs(decay*stock))))
    ceilings=np.asarray([float(plan['birth_rate_ceiling_mol_s'][e.name]) for e in EVENTS])
    bound=float(np.max(np.maximum(0,rates-ceilings)/(1e-30+1e-6*ceilings)))
    integral=float(np.max(np.maximum(0,births-np.asarray(TIMES)[:,None]*ceilings)/(1e-26+1e-6*np.asarray(TIMES)[:,None]*ceilings)))
    analytic=closed_RNA(source_model,'PTEN','k2822','k2963','k2540','k2681',np.asarray(TIMES))
    pten_RNA=states[:,names.index('m_PTEN')]
    errors={'counter_map':counter_map,'six_rate_replay':source_rate_replay_error(rates,replayed),'rate_ceiling':bound,
        'integral_ceiling':integral,'SPRY2_RHS_balance':balance,
        'PTEN_RNA_state':float(np.max(abs(pten_RNA-analytic['rna_nM'])/(1e-12+1e-6*abs(analytic['rna_nM'])))),
        'PTEN_RNA_counter':float(np.max(abs(births[:,0]-analytic['gross_rna_birth_mol'])/(1e-26+1e-6*analytic['gross_rna_birth_mol'])))}
    turnover=check_pool(np.asarray(TIMES),births[:,5],pool,decay)
    if case['transcription_off']:
        initial=source_model.getSpecies('m_SPRY2').getInitialConcentration();kd=source_model.getParameter('k2929').getValue()
        expected=initial*np.exp(-kd*np.asarray(TIMES));observed=states[:,names.index('m_SPRY2')]
        errors['SPRY2_RNA_decay']=float(np.max(abs(observed-expected)/(1e-12+1e-6*abs(expected))))
        ceiling=source_model.getParameter('k70_1').getValue()*initial*factor*(-np.expm1(-kd*np.asarray(TIMES)))/kd
        errors['SPRY2_protein_initial_RNA_bound']=float(np.max(np.maximum(0,births[:,5]-ceiling)/(1e-26+1e-6*ceiling)))
        if np.any(births[:,4]!=0) or np.any(rates[:,4]!=0) or births[-1,5]<=0 or rates[0,5]<=0:
            raise ValueError('TCoff must zero only new SPRY2 RNA while initial RNA permits protein births')
    if not turnover['passed'] or any(not np.isfinite(v) or v>1 for v in errors.values()):raise ValueError('Frozen source/bound/balance/analytic criterion failed')
    return {'passed':True,'domain':domains,'maximum_normalized_errors':errors,'SPRY2_pool':turnover,'final_birth_mol':births[-1].tolist(),
        'minimum_native_nM':float(np.min(states[:,:1196])),'minimum_selected_nM':float(np.min(retained)),
        'nfev':trace['nfev'],'njev':trace['njev'],'nlu':trace['nlu']}


def run(protocol,expected):
    plan=json.loads(Path(protocol).read_text());require_plan(plan)
    if digest(protocol)!=expected:raise ValueError('Protocol digest mismatch')
    authenticate(plan);resource.setrlimit(resource.RLIMIT_CPU,(420,420));os.sched_setaffinity(0,{0});os.umask(0o077)
    output=ROOT/plan['run_directory'];output.mkdir(exist_ok=False)
    result={'schema':'three_gene_expression_result_v3','passed':False,'failure':None,'protocol_sha256':expected,
        'completed_conditions':[],'conditions':{},'full_array_hashes':{},'saved_replay_scope':'43selected states only; full1196-state arrays are discarded after inRAM comparisons.'}
    started=time.monotonic();traces={};records=[{'states':np.full((10,43),np.nan),'births':np.full((10,6),np.nan),'rates':np.full((10,6),np.nan)} for _ in range(6)]
    def save_raw():
        body=pack_records(records)
        if len(body)!=plan['raw_bytes']:raise ValueError('Value-independent raw byte contract changed')
        # Only this fresh job's unsealed progress file is replaced. Its final
        # digest is sealed after all returns; prior accepted files are untouched.
        with (output/'raw.npz').open('wb') as stream:stream.write(body);stream.flush();os.fsync(stream.fileno())
    try:
        source=(ROOT/SOURCE).read_text();candidate,control=transcription_off(source)
        if control!=plan['control'] or audit_pool(source)!=plan['SPRY2_pool'] or audit_pool(candidate)!=plan['SPRY2_pool']:
            raise ValueError('Source/control/pool proof changed')
        document=libsbml.readSBMLFromString(source);model=document.getModel()
        tail=model.getSpecies('m_SPRY2').getInitialConcentration()*math.exp(-model.getParameter('k2929').getValue()*TIMES[-1])
        if tail!=plan['numerics']['SPRY2_positive_TCoff_tail_nM']:raise ValueError('Source positive RNA tail changed')
        (output/'manifest.json').write_text(json.dumps({'protocol_sha256':expected,'input_sha256':plan['input_sha256'],
            'control':control,'event_records':event_records(),'raw_layout':'Fixed30708B ZIP_STORED; not-yet-returned cases contain NaNs'},separators=(',',':'))+'\n')
        for index,case in enumerate(plan['conditions']):
            print('Running registered source case:',case['name'],flush=True)
            sbml=candidate if case['transcription_off'] else source
            ligands={s:case['EGF_initial_nM'] if s=='E' else 0 for s in LIGANDS}
            observer=NativeBirthEvents(sbml,ligands,EVENTS)
            original=observer.base(0,observer.initial_state[:-6]);wrapped=observer(0,observer.initial_state)[:-6]
            if not np.array_equal(original,wrapped):raise ValueError('Observer changed an original native derivative row')
            trace=simulate_spry2_events(sbml,ligands,np.asarray(TIMES),EVENTS,rtol=case['rtol'],positive_tail=tail)
            records[index]=capture(trace);result['completed_conditions'].append(case['name']);save_raw()
            traces[case['name']]=trace
            native=trace['native_concentrations'][:,:-6]
            result['full_array_hashes'][case['name']]={'native_values_f64_SHA256':hashlib.sha256(np.asarray(native,dtype='<f8').tobytes()).hexdigest(),
                'native_species_order_SHA256':hashlib.sha256(json.dumps(trace['species'][:-6],separators=(',',':')).encode()).hexdigest()}
            result['conditions'][case['name']]=assess(trace,observer,model,plan,case)
            # Numeric traces are retained; release completed native-engine cycles.
            del observer
            gc.collect()
        pairs={}
        for left,right in zip(CONDITION_NAMES[::2],CONDITION_NAMES[1::2]):
            comparison=convergence(traces[left],traces[right]);pairs[left]=comparison
            if max(comparison['all_state_maximum_normalized_error'],comparison['cumulative_maximum_normalized_error'])>1:
                raise ValueError('Full native/six-counter standard-tight convergence failed')
        result['in_memory_full_state_convergence']=pairs;legacy={}
        for name in ['no_EGF','EGF_1nM','EGF_1nM_tight']:
            with np.load(ROOT/'runs/dusp6_expression_v2'/(name+'.npz'),allow_pickle=False) as old:
                trace=traces[name];old_names=old['species'].tolist();native_names=trace['species'][:-6]
                if len(native_names)!=1196 or set(native_names)!=set(old_names[:-4]):raise ValueError('Legacy full-native identities changed')
                selected=reference_indices(old['times'],np.asarray(TIMES));a=trace['native_concentrations'][:,:-6]
                b=old['concentrations'][selected][:,[old_names.index(s) for s in native_names]]
                state=float(np.max(abs(a-b)/(1e-6+.005*np.maximum(abs(a),abs(b)))))
                a=trace['cumulative_birth_mol'][:,:4];b=old['cumulative_birth_mol'][selected]
                counters=float(np.max(abs(a-b)/(1e-26+1e-5*np.maximum(abs(a),abs(b)))))
                if max(state,counters)>1:raise ValueError('Existing four-owner native/counter comparison failed')
                legacy[name]={'all1196_states':state,'old_four_counters':counters}
        result['legacy_in_memory_comparisons']=legacy;result['passed']=True
    except Exception as error:
        result['failure']={'type':type(error).__name__,'message':str(error)}
        save_raw()
    try:
        authenticate(plan)
        if digest(protocol)!=expected:raise ValueError('Final protocol changed')
        result['all_pins_unchanged_after']=True
    except Exception as error:result.update(passed=False,integrity_failure=str(error))
    result.update(elapsed_seconds=time.monotonic()-started,raw_sha256=digest(output/'raw.npz'),raw_bytes=(output/'raw.npz').stat().st_size,
        environment={k:importlib.metadata.version(k) for k in ['numpy','scipy','python-libsbml','libroadrunner']},
        experimental_validation=False,metabolic_allocation_solved=False,source_cell_isoform_inferred=False)
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(body)>16384:raise ValueError('Compact summary16KiB cap including signed-component diagnostics')
    with (output/'summary.json').open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'failure':result['failure'],'summary_sha256':digest(output/'summary.json')}),flush=True)
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare');parser.add_argument('--run');parser.add_argument('--sha256');args=parser.parse_args()
    if args.prepare:prepare(args.prepare)
    elif args.run and args.sha256:raise SystemExit(run(args.run,args.sha256))
    else:parser.error('Use --prepare or exact --run/--sha256')
