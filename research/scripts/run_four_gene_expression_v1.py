#!/usr/bin/env python3
"""Eight observation-only births, delegating the unchanged six-owner proofs."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import importlib.metadata
import io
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
import run_three_gene_expression_v5 as accepted_v5
from vhcell.expression_events import NativeBirthEvents
from vhcell.spry2_integration import simulate_spry2_events
from vhcell.signaling import LIGANDS
from vhcell.four_gene_expression import (EVENTS,TIMES,CONDITION_NAMES,PIK3C2A_FORMS,PIK_INPUTS,
    audit_pik3c2a,pik_rna_reference,pik_pool_diagnostics)

SOURCE=accepted_v5.SOURCE
PARENT='models/three_gene_expression_v5.json'
PARENT_SUMMARY='runs/three_gene_expression_v5/summary.json'
RESOURCE='results/resource_budget_phase_v37.json'
FIXED_PINS={SOURCE:accepted_v5.NATIVE_SHA,
    'data/sparced/input_files/Species.txt':'7761c0ba305960908dbf7ff768c95750d177b8de49e915f1ef644af73b9914e8',
    PARENT:'0e639dadff095566990e9439e90cb2baf5b3ec023556e74ad3138d3ddd51be44',
    PARENT_SUMMARY:'d90aa18d82a135014dd8f78224dd0d97f5579ed8adfcf9278f03e637b336b92a',
    'results/three_gene_expression_saved_review_v5.json':'7f954c6e6e23df22e3ce9b08ba2fcd397643502252422c0af66c6d7d352cf628',
    'results/three_gene_expression_v5_preservation.json':'c8317d9c0759ada517716c7bf25615c10a22153d4cf3c835ab9303b4ec97b48a',
    'results/pik3c2a_encoding_v1.json':'71b90abd544e7e3ac7615a00c39d767470d4aab849a26fc53894963326887744',
    'results/pik3c2a_encoding_preservation_v1.json':'c0e17518684e484d669d6f03efc41f0b1612b4e03bc0778d3299bc2fb9b2e396',
    RESOURCE:'16d7210a28dbbed2c499f03ca8c4e4be8da0a8de69b978ba9ec09a6c830bfc4b'}
INPUTS=(*FIXED_PINS,'src/vhcell/__init__.py','src/vhcell/four_gene_expression.py',
    'tests/test_four_gene_expression.py','scripts/run_four_gene_expression_v1.py',
    'tests/test_four_gene_expression_worker_v1.py','scripts/launch_four_gene_expression_v1.py',
    'tests/test_four_gene_expression_launcher_v1.py','docs/FOUR_GENE_EXPRESSION_PLAN.md',
    'code_history/review_four_gene_expression_root_v1.py','scripts/run_three_gene_expression_v5.py',
    'src/vhcell/three_gene_expression.py','src/vhcell/expression_events.py','src/vhcell/spry2_integration.py',
    'src/vhcell/expression_amounts.py','src/vhcell/signaling_sparse.py','src/vhcell/signaling.py',
    'scripts/run_dusp6_expression.py','scripts/audit_pten_pool.py','scripts/audit_pten_transcription.py',
    'scripts/run_python.py','scripts/supervise_lm_payloads.py','requirements.lock.txt')
FULL_JOURNAL=Path('/home/ubuntu/.cache/vhcell-four-gene-expression-v1')
JOURNAL_CAP=1048576
JOURNAL_METADATA_CAP=65536
FULL_STATE_BYTES=96448


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def conditions():return accepted_v5.conditions()


def journal_contract():
    return {'path':str(FULL_JOURNAL),'maximum_bytes':JOURNAL_CAP,'shape':[10,1204],
        'dtype':'float64','maximum_species_JSON_bytes':JOURNAL_METADATA_CAP,'normal_array_bytes':FULL_STATE_BYTES,
        'files':'Six returned arrays plus shared species.json; unexpected numeric returns are preserved within cap before assessment.'}


def profile_contract():
    """Root-owned preparer copies these exact fields, then appends static proofs."""
    return {'schema':'four_gene_expression_v1','source':SOURCE,'run_directory':'runs/four_gene_expression_v1',
        'parent_V5_protocol':PARENT,'times':list(TIMES),'events':[asdict(e) for e in EVENTS],
        'conditions':conditions(),'maximum_code_bytes':163840,'full_state_journal':journal_contract(),
        'PIK3C2A_strict_inputs':list(PIK_INPUTS),
        'new_owner_criteria':{'source_rate_replay':'1e-40mol/s+1e-12relative',
            'source_balance_RHS':'1e-40mol/s+1e-12grossrelative','RNA_analytic':'1e-12nM+1e-6relative',
            'RNA_counter':'1e-26mol+1e-6relative','rate_ceiling':'1e-30mol/s+1e-6ceiling',
            'integral_ceiling':'1e-26mol+1e-6ceiling_integral','native_state_floor_nM':-1e-9,
            'strict_actual_input_minimum_nM':0.,'PI3K2_aggregate_minimum_nM':0.,
            'stock_scope':'Signed forms preserved; weighted-loss identity, not an unconditional continuous decay envelope.'}}


def require_plan(plan):
    if (plan.get('status')!='FROZEN' or any(plan.get(k)!=v for k,v in profile_contract().items())
            or set(plan.get('input_sha256',{}))!=set(INPUTS) or 'PIK3C2A_source' not in plan
            or plan.get('limits',{}).get('CPU_seconds')!=900):
        raise ValueError('Exact frozen eight-owner source contract and dependency set required')


def read_parent():
    return json.loads((ROOT/PARENT).read_text())


def authenticate(plan):
    for name,checksum in plan['input_sha256'].items():
        if digest(ROOT/name)!=checksum:raise ValueError('Changed input '+name)
    if any(plan['input_sha256'].get(n)!=h for n,h in FIXED_PINS.items()):
        raise ValueError('Required source/reference/parent/resource pin changed')
    accepted_v5.authenticate(read_parent())


def parent_journal():
    """Read only the authenticated, accepted six-owner full-state evidence."""
    summary=json.loads((ROOT/PARENT_SUMMARY).read_text());record=summary['full_state_journal']
    prefix=Path(record['path'])
    if prefix!=accepted_v5.FULL_JOURNAL or prefix.is_symlink():raise ValueError('Accepted parent journal path required')
    inventory=accepted_v5.journal_inventory(prefix)
    if inventory!=record['inventory']:raise ValueError('Accepted parent journal bytes or modes changed')
    return prefix,json.loads((prefix/'species.json').read_text())


def legacy_projection(trace):
    """An explicit copied projection; never monkeypatch the accepted worker."""
    check_trace(trace)
    old=dict(trace)
    old.update(events=EVENTS[:6],species=list(trace['species'][:1202]),
        times=np.asarray(trace['times']).copy(),
        native_concentrations=np.asarray(trace['native_concentrations'])[:,:1202].copy(),
        cumulative_birth_mol=np.asarray(trace['cumulative_birth_mol'])[:,:6].copy(),
        birth_rate_mol_s=np.asarray(trace['birth_rate_mol_s'])[:,:6].copy())
    return old


def legacy_assessment(trace,observer,source_model,parent,case):
    return accepted_v5.assess(legacy_projection(trace),observer,source_model,parent,case)


def check_trace(trace):
    names=trace['species'];values=np.asarray(trace['native_concentrations'])
    expected=['cumulative_'+e.name+'_birth_reference' for e in EVENTS]
    if (trace['events']!=EVENTS or len(names)!=1204 or len(set(names))!=1204 or list(names[-8:])!=expected
            or not np.array_equal(trace['times'],TIMES) or values.shape!=(10,1204) or values.dtype!=np.dtype('<f8')
            or not np.isfinite(values).all() or np.min(values[:,:1196])<-1e-9):
        raise ValueError('Finite full native/eight-counter identity, grid, shape and dtype required')
    for key in ['cumulative_birth_mol','birth_rate_mol_s']:
        a=np.asarray(trace[key])
        if a.shape!=(10,8) or not np.isfinite(a).all():raise ValueError('Finite complete eight-event matrices required')
    if np.any(trace['birth_rate_mol_s']<0) or np.any(np.diff(trace['cumulative_birth_mol'],axis=0)<-1e-28):
        raise ValueError('Unchanged nonnegative-rate/monotone-counter checks failed')


def compare_parent(trace,old_values,metadata):
    check_trace(trace);old=np.asarray(old_values)
    if (metadata['species']!=trace['species'][:1202] or metadata['times']!=list(TIMES)
            or metadata['shape']!=[10,1202] or old.shape!=(10,1202) or old.dtype!=np.dtype('<f8')
            or not np.isfinite(old).all()):raise ValueError('Exact accepted parent grid/state/counter order required')
    a=trace['native_concentrations'][:,:1196];b=old[:,:1196]
    native=float(np.max(abs(a-b)/(1e-6+.005*np.maximum(abs(a),abs(b)))))
    a=trace['cumulative_birth_mol'][:,:6];b=old[:,1196:1202]*trace['volume_litre']*1e-9
    counter=float(np.max(abs(a-b)/(1e-26+1e-5*np.maximum(abs(a),abs(b)))))
    if max(native,counter)>1:raise ValueError('Accepted parent native/old-six comparison failed')
    return {'all1196_states':native,'old_six_counters':counter}


def journal_inventory(prefix):
    prefix=Path(prefix)
    if prefix.is_symlink():raise ValueError('Journal symlink forbidden')
    if not prefix.exists():return {}
    st=prefix.stat()
    if not prefix.is_dir() or st.st_uid!=os.getuid() or st.st_mode&0o777!=0o700:
        raise ValueError('Private owned journal directory mode700 required')
    allowed={*(n+'.npy' for n in CONDITION_NAMES),'species.json'};inventory={}
    for p in prefix.iterdir():
        s=p.lstat()
        if (p.name not in allowed or p.is_symlink() or not p.is_file() or s.st_nlink!=1
                or s.st_uid!=os.getuid() or s.st_mode&0o777!=0o600):raise ValueError('Unexpected private journal entry')
        if s.st_size>(JOURNAL_METADATA_CAP if p.name=='species.json' else JOURNAL_CAP):raise ValueError('Journal file cap')
        inventory[p.name]={'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'sha256':digest(p)}
    if max(st.st_size+sum(v['bytes'] for v in inventory.values()),st.st_blocks*512+sum(v['allocated_bytes'] for v in inventory.values()))>JOURNAL_CAP:
        raise ValueError('Full journal logical/allocated cap')
    return inventory


def save_full_state(prefix,name,trace,protocol_sha,input_sha256=None):
    """Persist returned numeric values losslessly, including failed returns."""
    prefix=Path(prefix);inventory=journal_inventory(prefix)
    if name not in CONDITION_NAMES:raise ValueError('Registered case required')
    target=prefix/(name+'.npy')
    if target.exists():raise FileExistsError('Returned case already journaled')
    values=np.asarray(trace['native_concentrations'])
    if values.dtype.kind not in 'biufc' or values.nbytes>JOURNAL_CAP:
        raise ValueError('Unsupported/oversize return cannot be fully preserved under private cap')
    stream=io.BytesIO();np.lib.format.write_array(stream,values,version=(1,0),allow_pickle=False);body=stream.getvalue()
    order=prefix/'species.json'
    metadata=json.loads(order.read_text()) if order.exists() else {
        'species':list(trace['species']),'times':np.asarray(trace['times']).tolist(),'shape':[10,1204],
        'protocol_sha256':protocol_sha,'input_sha256':input_sha256 or {},'cases':{}}
    order_matches=(metadata['species']==list(trace['species']) and metadata['times']==np.asarray(trace['times']).tolist()
        and metadata['protocol_sha256']==protocol_sha and metadata['input_sha256']==(input_sha256 or {}))
    metadata['cases'][name]={'observed_shape':list(values.shape),'observed_dtype':str(values.dtype),
        'order_matches':order_matches,'sha256':hashlib.sha256(body).hexdigest()}
    encoded=(json.dumps(safe_json(metadata),separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(encoded)>JOURNAL_METADATA_CAP:raise ValueError('Shared journal metadata cap')
    block=os.statvfs(prefix).f_frsize;rounded=lambda n:((n+block-1)//block)*block
    others=[r for n,r in inventory.items() if n!='species.json'];st=prefix.stat()
    if max(st.st_size+sum(r['bytes'] for r in others)+len(body)+len(encoded),
            st.st_blocks*512+block+sum(r['allocated_bytes'] for r in others)+rounded(len(body))+rounded(len(encoded)))>JOURNAL_CAP:
        raise ValueError('Returned array cannot be fully preserved under remaining journal cap')
    with os.fdopen(os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as handle:
        handle.write(body);handle.flush();os.fsync(handle.fileno())
    with os.fdopen(os.open(order,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600),'wb') as handle:
        handle.write(encoded);handle.flush();os.fsync(handle.fileno())
    if not order_matches:raise ValueError('Returned journal state/grid/provenance order changed; raw preserved')
    return journal_inventory(prefix)


def safe_json(value):
    if isinstance(value,dict):return {k:safe_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [safe_json(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else str(float(value))
    if isinstance(value,np.generic):return value.item()
    return value


class AssessmentError(ValueError):
    def __init__(self,report):
        super().__init__('Registered PIK3C2A source/analytic/balance criterion failed')
        self.assessment=safe_json(report)


def normalized_balance(direct,birth,loss):
    gross=abs(birth)+abs(loss)
    if not all(math.isfinite(v) for v in [direct,birth,loss,gross]):
        raise ValueError('Nonfinite source weighted-loss balance')
    return abs(direct-(birth-loss))/(1e-40+1e-12*gross)


def assess(trace,observer,model,parent,plan,case):
    old=legacy_assessment(trace,observer,model,parent,case)
    states=trace['native_concentrations'];names=trace['species'];proof=plan['PIK3C2A_source']
    actual=states[:,[names.index(n) for n in PIK_INPUTS]]
    if np.any(actual<0):raise ValueError('PIK3C2A actual promoter/RNA/EIF4E input is negative')
    forms=states[:,[names.index(n) for n in PIK3C2A_FORMS]];pool=pik_pool_diagnostics(forms,proof)
    births=trace['cumulative_birth_mol'];rates=trace['birth_rate_mol_s'];factor=trace['volume_litre']*1e-9
    if np.any(births[:,6:]<0):raise ValueError('Negative PIK3C2A gross births')
    rr=observer.base.roadrunner;order=list(rr.model.getFloatingSpeciesIds());selected=[names.index(n) for n in order]
    pi=[order.index(n) for n in PIK3C2A_FORMS];ri=list(rr.model.getReactionIds())
    owners=[ri.index(e.reaction) for e in EVENTS[6:]];replayed=[];balance=0.
    for t,state,loss in zip(TIMES,states,pool['weighted_loss_nM_s']):
        derivative=observer.base(t,state[selected]);replayed.append(np.asarray(rr.model.getReactionRates(),float)[owners]*1e-9)
        direct=float(np.sum(derivative[pi]))*factor
        balance=max(balance,normalized_balance(direct,replayed[-1][1],loss*factor))
    ceiling=np.asarray([proof['birth_rate_ceiling_mol_s'][e.name] for e in EVENTS[6:]])
    rna,analytic_births=pik_rna_reference(proof,TIMES);observed=states[:,names.index('m_PIK3C2A')]
    integral=np.asarray(TIMES)[:,None]*ceiling
    linear=np.asarray(TIMES)*proof['RNA_birth_constant_mol_s']
    errors={'counter_map':float(np.max(abs(states[:,-2:]*factor-births[:,6:])/(1e-40+1e-13*abs(births[:,6:])))),
        'two_rate_replay':accepted_v5.source_rate_replay_error(rates[:,6:],replayed),'PI3K2_RHS_balance':balance,
        'RNA_analytic':float(np.max(abs(observed-rna)/(1e-12+1e-6*abs(rna)))),
        'RNA_counter':float(np.max(abs(births[:,6]-analytic_births)/(1e-26+1e-6*abs(analytic_births)))),
        'RNA_linear_counter':float(np.max(abs(births[:,6]-linear)/(1e-26+1e-6*abs(linear)))),
        'rate_ceiling':float(np.max(np.maximum(0,rates[:,6:]-ceiling)/(1e-30+1e-6*ceiling))),
        'integral_ceiling':float(np.max(np.maximum(0,births[:,6:]-integral)/(1e-26+1e-6*integral)))}
    report={'passed':all(np.isfinite(v) and v<=1 for v in errors.values()),'maximum_normalized_errors':errors,
        'PI3K2_pool':pool,'minimum_actual_input_nM':float(actual.min()),'final_birth_mol':births[-1].tolist()}
    if not report['passed']:raise AssessmentError(report)
    return {'passed':True,'accepted_six_owner_assessment':old,'PIK3C2A':report}


def write_json(path,value,plan):
    body=(json.dumps(safe_json(value),separators=(',',':'),allow_nan=False)+'\n').encode()
    limit={'manifest.json':8192,'summary.json':24576}.get(path.name)
    if limit is None or len(body)>limit:raise ValueError('Registered output JSON cap')
    names=plan['phase_files']
    if str(path.relative_to(ROOT)) not in names:raise ValueError('Output missing from complete source phase')
    spent=sum((ROOT/n).stat().st_size for n in names if (ROOT/n).is_file())
    if spent+len(body)>plan['maximum_code_bytes']:raise ValueError('Complete source phase cap')
    with path.open('xb') as stream:stream.write(body);stream.flush();os.fsync(stream.fileno())


def run(protocol,expected):
    plan=json.loads(Path(protocol).read_text());require_plan(plan)
    if digest(protocol)!=expected:raise ValueError('Protocol digest mismatch')
    authenticate(plan);old_prefix,old_metadata=parent_journal();parent=read_parent()
    resource.setrlimit(resource.RLIMIT_CPU,(900,900));os.sched_setaffinity(0,{0});os.umask(0o077)
    output=ROOT/plan['run_directory'];output.mkdir(exist_ok=False)
    if FULL_JOURNAL.parent.is_symlink():raise ValueError('Private parent symlink forbidden')
    FULL_JOURNAL.mkdir(mode=0o700,exist_ok=False)
    result={'schema':'four_gene_expression_result_v1','passed':False,'failure':None,'protocol_sha256':expected,
        'completed_conditions':[],'conditions':{},'full_state_journal':{'path':str(FULL_JOURNAL),'inventory':{}},
        'all_pins_unchanged_after':False,'experimental_validation':False,'metabolic_allocation_solved':False,
        'source_cell_isoform_inferred':False}
    started=time.monotonic();traces={}
    try:
        source=(ROOT/SOURCE).read_text();candidate,control=accepted_v5.transcription_off(source)
        if (control!=parent['control'] or accepted_v5.audit_pool(source)!=parent['SPRY2_pool']
                or accepted_v5.audit_pool(candidate)!=parent['SPRY2_pool']
                or audit_pik3c2a(source)!=plan['PIK3C2A_source'] or audit_pik3c2a(candidate)!=plan['PIK3C2A_source']):
            raise ValueError('Unchanged parent/control/new ownership proofs required')
        document=libsbml.readSBMLFromString(source);model=document.getModel()
        tail=model.getSpecies('m_SPRY2').getInitialConcentration()*math.exp(-model.getParameter('k2929').getValue()*TIMES[-1])
        if tail!=parent['numerics']['SPRY2_positive_TCoff_tail_nM']:raise ValueError('Parent positive RNA tail changed')
        write_json(output/'manifest.json',{'protocol_sha256':expected,'input_sha256':plan['input_sha256'],
            'event_records':[asdict(e) for e in EVENTS],'parent_V5_protocol_sha256':FIXED_PINS[PARENT],
            'full_state_journal':journal_contract(),'scope':'Unchanged1196 equations; eight observation-only gross births.'},plan)
        for case in plan['conditions']:
            print('Running registered source case:',case['name'],flush=True)
            sbml=candidate if case['transcription_off'] else source
            ligands={s:case['EGF_initial_nM'] if s=='E' else 0 for s in LIGANDS}
            observer=NativeBirthEvents(sbml,ligands,EVENTS)
            original=observer.base(0,observer.initial_state[:-8]);wrapped=observer(0,observer.initial_state)[:-8]
            if not np.array_equal(original,wrapped):raise ValueError('Observer changed an original derivative row')
            trace=simulate_spry2_events(sbml,ligands,np.asarray(TIMES),EVENTS,rtol=case['rtol'],positive_tail=tail)
            result['full_state_journal']['inventory']=save_full_state(FULL_JOURNAL,case['name'],trace,expected,plan['input_sha256'])
            result['completed_conditions'].append(case['name']);traces[case['name']]=trace
            result['conditions'][case['name']]=assess(trace,observer,model,parent,plan,case)
            del observer
            gc.collect()
        pairs={};comparisons={}
        for left,right in zip(CONDITION_NAMES[::2],CONDITION_NAMES[1::2]):
            report=accepted_v5.convergence(traces[left],traces[right]);pairs[left]=report
            if max(report['all_state_maximum_normalized_error'],report['cumulative_maximum_normalized_error'])>1:
                raise ValueError('Native/eight-counter standard-tight convergence failed')
        result['full_state_convergence']=pairs
        for name in CONDITION_NAMES:
            comparisons[name]=compare_parent(traces[name],np.load(old_prefix/(name+'.npy'),allow_pickle=False),old_metadata)
        result['parent_V5_comparisons']=comparisons;result['passed']=True
    except Exception as error:
        result['failure']={'type':type(error).__name__,'message':str(error)}
        if hasattr(error,'assessment'):result['failure']['assessment']=error.assessment
    try:
        result['full_state_journal']['inventory']=journal_inventory(FULL_JOURNAL)
        authenticate(plan);parent_journal()
        if digest(protocol)!=expected:raise ValueError('Final protocol changed')
        result['all_pins_unchanged_after']=True
    except Exception as error:result.update(passed=False,integrity_failure=str(error))
    result.update(elapsed_seconds=time.monotonic()-started,
        environment={n:importlib.metadata.version(n) for n in ['numpy','scipy','python-libsbml','libroadrunner']},
        return_preservation='Returned arrays only; internal partial solver states rejected before helper return are unavailable.')
    write_json(output/'summary.json',result,plan)
    print(json.dumps({'passed':result['passed'],'failure':result['failure'],'summary_sha256':digest(output/'summary.json')}),flush=True)
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();raise SystemExit(run(args.run,args.sha256))
