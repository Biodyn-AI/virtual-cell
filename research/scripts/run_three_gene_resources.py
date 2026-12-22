"""Six independent birth owners on one conditional metabolic operator.

Preparation is pure; a successful pinned expression run and a root-frozen
registration are prerequisites for any new LP. Accepted four-owner code stays
unchanged. Sparse artifacts retain exact float64 values, not thresholded fluxes.
"""
import io
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
NAMES=('PTEN_RNA','PTEN_protein','DUSP6_RNA','DUSP6_protein','SPRY2_RNA','SPRY2_protein')
STRICT_INPUTS=('m_PTEN','m_DUSP6','m_SPRY2','ag_PTEN','ag_DUSP6','ag_SPRY2','ig_SPRY2','EIF4E','ppERKnuc','pRSKnuc')
DRY_MASS_PG=100.
EVENTS=[{'name':name,'reaction':reaction,'product':product} for name,reaction,product in zip(NAMES,
    ('vTC102','vTL102','vTC92','vTL92','vTC68','vTL68'),('m_PTEN','PTEN','m_DUSP6','MKP3','m_SPRY2','Sp'))]
CONDITIONS=('no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight','EGF_1nM_SPRY2_TCoff','EGF_1nM_SPRY2_TCoff_tight')
TIMES=(0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.)
PHASE='results/resource_budget_phase_v21.json'
PHASE_SHA='507099f9acb1dca150d053b4c0e79b921f519991652a8cb4f9735b0d49c8d509'
SOURCE_PLAN='models/three_gene_expression_v5.json'
SOURCE_SHA='0e639dadff095566990e9439e90cb2baf5b3ec023556e74ad3138d3ddd51be44'
SOURCE_WORKER='scripts/run_three_gene_expression_v5.py'
SOURCE_CONTROLLER='scripts/launch_three_gene_expression_v5.py'
SOURCE_ENVELOPE='models/three_gene_execution_envelope_v1.json'
ENVELOPE_SHA='92ffc1bd406142fa08dbeaa9253c4569fdd591ac8fca121280e34108b49ec1e4'
ACTUAL_CONTROLLER='scripts/launch_three_gene_execution_envelope_v1.py'
SOURCE_APPROVALS=('results/three_gene_expression_root_review_v5.json','results/three_gene_expression_prelaunch_review_v5.json')
ENVELOPE_APPROVALS=('results/three_gene_execution_envelope_root_review_v1.json','results/three_gene_execution_envelope_prelaunch_review_v1.json')
ENVELOPE_LIMITS={'RSS_bytes':2147483648,'prelaunch_MemAvailable_bytes':8589934592,'live_MemAvailable_bytes':6442450944,
    'CPU_seconds':900,'child_wall_seconds':1080,'whole_wall_seconds':1110,'rolling_reserve_bytes':1179648,'maximum_code_bytes':32768}
SOURCE_CLOSURE='results/three_gene_expression_v5_preservation.json'
ENV_CLOSURE='results/three_gene_execution_envelope_preservation_v1.json'
CLOSED_PINS={SOURCE_CLOSURE:'c8317d9c0759ada517716c7bf25615c10a22153d4cf3c835ab9303b4ec97b48a',
    ENV_CLOSURE:'9db3244b58165eec5d808b1e4d1f7b089bbe6598d5753c22fd8f16371ff0f458',
    'results/three_gene_expression_saved_review_v5.json':'7f954c6e6e23df22e3ce9b08ba2fcd397643502252422c0af66c6d7d352cf628'}
SOURCE_FULL=Path('/home/ubuntu/.cache/vhcell-expression-full-v5')
JOURNAL=Path('/home/ubuntu/.cache/vhcell-six-owner-journal-v1')
OLD='models/pten_dusp6_resource_protocol_v1.json'
OLD_SHA='4f926858581dea5c2b981eb85e302e24333d45f85c8b79fe119593d499e6cd65'
CONTEXTS=['Human2_Ham_QC','MCF10A_REGP']
OUT='runs/three_gene_resources_v1'
LIMITS={'cpu':0,'worker_CPU_seconds':600,'child_wall_seconds':870,'whole_wall_seconds':900,'kill_grace_seconds':5,
        'RSS_bytes':2147483648,'prelaunch_MemAvailable_bytes':8589934592,'live_MemAvailable_bytes':6442450944,
        'log_bytes':4096,'core_limit':0}
CODE_FILES=['scripts/run_three_gene_resources.py','tests/test_three_gene_resources.py',
 'scripts/launch_three_gene_resources.py','tests/test_three_gene_resource_launch.py','scripts/run_three_gene_resources.sh',
 'models/three_gene_resource_draft_v1.json','models/three_gene_resource_v1.json',
 'docs/THREE_GENE_RESOURCE_PLAN.md','docs/THREE_GENE_RESOURCE_RESULT.md',
 'results/three_gene_resource_root_review_v1.json','results/three_gene_resource_peer_review_v1.json',
 'code_history/review_three_gene_resources_root_v1.py','code_history/review_three_gene_resources_peer_v1.py',
 OUT+'/manifest.json',OUT+'/summary.json','runs/three_gene_resources_v1_launch.json','runs/three_gene_resources_v1.log',
 'runs/three_gene_resources_v1_exit.json','results/three_gene_resource_completed_v1.json']


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def input_path(name):
    path=Path(name)
    if not path.is_absolute():path=ROOT/path
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):raise ValueError('Project-owned regular input required')
    return path


def verify(pins):
    for name,checksum in pins.items():
        if digest(input_path(name))!=checksum:raise ValueError('Changed pinned input: '+name)


def required_inputs(plan):
    return {*CODE_FILES[:5],OLD,PHASE,SOURCE_ENVELOPE,ACTUAL_CONTROLLER,*CLOSED_PINS,plan['expression_plan'],plan['expression_review'],
        plan['expression_exit'],plan['expression_launch'],
        *[plan['expression_directory']+'/'+n for n in ['summary.json','manifest.json','raw.npz']]}


def require_plan(plan):
    if (plan.get('schema')!='six_owner_resources_v1' or plan.get('status')!='FROZEN'
            or plan.get('contexts')!=CONTEXTS or plan.get('events')!=EVENTS
            or plan.get('dry_mass_pg')!=100 or plan.get('output')!=OUT
            or plan.get('limits')!=LIMITS
            or plan.get('code_cap')!=131072 or plan.get('raw_cap')!=65536
            or plan.get('journal_cap')!=2097152
            or not all(k in plan for k in ['expression_plan','expression_directory','expression_review','expression_exit','expression_launch'])
            or set(plan.get('input_sha256',{}))!=required_inputs(plan)):
        raise ValueError('Exact frozen six-owner registration required before any model load')
    if plan['input_sha256'].get(OLD)!=OLD_SHA or plan['input_sha256'].get(PHASE)!=PHASE_SHA:
        raise ValueError('Accepted historical chemistry/resource pins required')
    if plan['expression_plan']!=SOURCE_PLAN or plan['input_sha256'].get(SOURCE_PLAN)!=SOURCE_SHA or plan['input_sha256'].get(SOURCE_ENVELOPE)!=ENVELOPE_SHA:
        raise ValueError('Only the accepted V5 source and actual execution envelope authorize admission')
    for name in plan['input_sha256']:
        if str(input_path(name).relative_to(ROOT))!=name:raise ValueError('Canonical project paths required')


def validate_expression(plan,summary,manifest,saved,plan_sha):
    """Intake only the complete successful six-owner source observation run."""
    from vhcell.three_gene_expression import RETAINED_STATES,SPRY2_FORMS
    if (plan.get('schema')!='three_gene_expression_v5' or plan.get('status')!='FROZEN'
            or plan.get('times')!=list(TIMES) or plan.get('events')!=EVENTS
            or [x['name'] for x in plan['conditions']]!=list(CONDITIONS)
            or plan.get('retained_states')!=list(RETAINED_STATES)
            or plan.get('criteria',{}).get('strict_source_inputs')!=list(STRICT_INPUTS)
            or plan.get('criteria',{}).get('native_state_floor_nM')!=-1e-9
            or plan.get('criteria',{}).get('SPRY2_aggregate_minimum_nM')!=0.
            or summary.get('schema')!='three_gene_expression_result_v3' or summary.get('passed') is not True
            or summary.get('failure') is not None or summary.get('all_pins_unchanged_after') is not True
            or summary.get('protocol_sha256')!=plan_sha or manifest.get('protocol_sha256')!=plan_sha
            or manifest.get('input_sha256')!=plan['input_sha256'] or manifest.get('event_records')!=EVENTS
            or manifest.get('control')!=plan['control'] or summary.get('completed_conditions')!=list(CONDITIONS)
            or set(summary.get('conditions',{}))!=set(CONDITIONS)
            or any(summary.get(k) is not False for k in ['experimental_validation','metabolic_allocation_solved','source_cell_isoform_inferred'])):
        raise ValueError('A complete successful pinned source protocol/manifest is required')
    for name,condition in summary['conditions'].items():
        proof={'counter_map','six_rate_replay','rate_ceiling','integral_ceiling','SPRY2_RHS_balance','PTEN_RNA_state','PTEN_RNA_counter'}
        if 'TCoff' in name:proof|={'SPRY2_RNA_decay','SPRY2_protein_initial_RNA_bound'}
        if (condition.get('passed') is not True or condition.get('SPRY2_pool',{}).get('passed') is not True
                or set(condition['maximum_normalized_errors'])!=proof
                or any(not math.isfinite(x) or not 0<=x<=1 for x in condition['maximum_normalized_errors'].values())):
            raise ValueError('Every source ownership/balance condition must pass')
    for group in ['in_memory_full_state_convergence','legacy_in_memory_comparisons']:
        values=summary.get(group,{})
        owners=set(CONDITIONS[::2]) if group.startswith('in_memory') else {'no_EGF','EGF_1nM','EGF_1nM_tight'}
        fields={'all_state_maximum_normalized_error','cumulative_maximum_normalized_error','per_event_cumulative_maximum_normalized_error'} if group.startswith('in_memory') else {'all1196_states','old_four_counters'}
        if set(values)!=owners or any(set(row)!=fields for row in values.values()):
            raise ValueError('Native/counter convergence and legacy comparison must pass')
        for row in values.values():
            scalar=[x for k,x in row.items() if k!='per_event_cumulative_maximum_normalized_error']
            if group.startswith('in_memory'):
                events=row['per_event_cumulative_maximum_normalized_error']
                if set(events)!=set(NAMES):raise ValueError('All six counter convergence owners required')
                scalar.extend(events.values())
            if any(not math.isfinite(x) or not 0<=x<=1 for x in scalar):
                raise ValueError('Convergence exceeds its registered criterion')
    labels=lambda key:[x.decode('ascii') for x in saved[key]]
    if (labels('event_labels')!=list(NAMES) or labels('condition_labels')!=list(CONDITIONS)
            or labels('reaction_labels')!=[e['reaction'] for e in EVENTS]
            or labels('product_labels')!=[e['product'] for e in EVENTS]
            or labels('state_labels')!=plan['retained_states'] or len(set(labels('state_labels')))!=43
            or not np.array_equal(saved['times'],TIMES)
            or any(not np.array_equal(saved[key],np.arange(n)) for key,n in [('condition_ids',6),('event_ids',6),('state_ids',43)])):
        raise ValueError('Exact raw source owner/condition/grid identity required')
    states,births,rates=[saved[k] for k in ['states','births','rates']]
    if (states.shape!=(6,10,43) or births.shape!=(6,10,6) or rates.shape!=births.shape
            or any(a.dtype!=np.dtype('<f8') or not np.isfinite(a).all() for a in [states,births,rates])
            or np.any(states<-1e-9) or np.any(births<0) or np.any(rates<0)
            or np.any(births[:,0]!=0) or np.any(np.diff(births,axis=1)<-1e-28)):
        raise ValueError('Finite independently owned nonnegative source rates/amounts required')
    actual=states[:,:,[RETAINED_STATES.index(n) for n in STRICT_INPUTS]]
    forms=states[:,:,[RETAINED_STATES.index(n) for n in SPRY2_FORMS]]
    if np.any(actual<0) or np.any(forms.sum(axis=2)<0):
        raise ValueError('Strict source-law inputs and summed SPRY2 stock must stay nonnegative')
    for i,name in enumerate(CONDITIONS):
        domain=summary['conditions'][name].get('domain',{})
        if (not math.isfinite(domain.get('minimum_native_nM',math.nan)) or domain['minimum_native_nM']<-1e-9
                or domain.get('minimum_actual_input_nM')!=float(actual[i].min())
                or domain.get('SPRY2_component_minimum_nM')!=float(forms[i].min())
                or domain.get('SPRY2_negative_component_cells')!=int(np.count_nonzero(forms[i]<0))
                or domain.get('individual_SPRY2_forms_exactly_nonnegative') is not bool(np.all(forms[i]>=0))
                or not math.isfinite(domain.get('SPRY2_aggregate_minimum_nM',math.nan)) or domain['SPRY2_aggregate_minimum_nM']<0):
            raise ValueError('Retained signed-component/actual-input diagnostics disagree')
    if set(plan['birth_rate_ceiling_mol_s'])!=set(NAMES):raise ValueError('Six source ceilings required')
    ceiling=np.asarray([plan['birth_rate_ceiling_mol_s'][n] for n in NAMES])
    if (not np.isfinite(ceiling).all() or np.any(ceiling<=0)
            or np.any(rates-ceiling>1e-30+1e-6*ceiling)
            or np.any(births-np.asarray(TIMES)[None,:,None]*ceiling>1e-26+1e-6*np.asarray(TIMES)[None,:,None]*ceiling)
            or any(not np.array_equal(births[i,-1],summary['conditions'][n]['final_birth_mol']) for i,n in enumerate(CONDITIONS))
            or np.any(births[4:, :,4]!=0) or np.any(rates[4:,:,4]!=0)
            or np.any(births[4:,-1,5]<=0) or np.any(rates[4:,0,5]<=0)):
        raise ValueError('Source independent event totals/ceilings/TCoff ownership disagree')
    return rates,births,ceiling


def validate_execution(source,envelope,launch,ended,seals):
    """Separate unchanged scientific registration from the actual controller."""
    if (seals['source']!=SOURCE_SHA or seals['envelope']!=ENVELOPE_SHA
            or envelope.get('schema')!='three_gene_execution_envelope_v1' or envelope.get('status')!='FROZEN'
            or envelope.get('source_protocol')!=SOURCE_PLAN or envelope.get('source_sha256')!=SOURCE_SHA
            or source.get('schema')!='three_gene_expression_v5' or source.get('status')!='FROZEN'
            or envelope.get('limits')!=ENVELOPE_LIMITS
            or set(envelope.get('source_approvals',{}))!=set(SOURCE_APPROVALS)
            or set(launch.get('approval_sha256',{}))!=set(ENVELOPE_APPROVALS)):
        raise ValueError('Frozen scientific source AND explicit execution envelope required')
    if (ENVELOPE_LIMITS['RSS_bytes']>source['limits']['RSS_bytes']
            or any(ENVELOPE_LIMITS[k]!=source['limits'][k] for k in ['CPU_seconds','child_wall_seconds','whole_wall_seconds','rolling_reserve_bytes'])
            or ENVELOPE_LIMITS['live_MemAvailable_bytes']!=source['limits']['MemAvailable_min_bytes']):
        raise ValueError('Runtime override must preserve science/CPU/wall and narrow RSS')
    expected={'protocol_sha256':SOURCE_SHA,'source_protocol_sha256':SOURCE_SHA,'envelope_sha256':ENVELOPE_SHA,
        'launcher_sha256':envelope['input_sha256'][ACTUAL_CONTROLLER],'limits':ENVELOPE_LIMITS,'core_limits':[0,0],
        'source_approval_sha256':envelope['source_approvals'],'approval_sha256':launch['approval_sha256']}
    if any(record.get(k)!=value for record in [launch,ended] for k,value in expected.items()):
        raise ValueError('Actual source/envelope/controller/approval provenance differs')
    command=[str(ROOT/'.venv/bin/python'),'-B',str(ROOT/'scripts/run_python.py'),'-B',str(ROOT/SOURCE_WORKER),
        '--run',str(ROOT/SOURCE_PLAN),'--sha256',SOURCE_SHA]
    if (launch.get('command')!=command
            or launch.get('source_launcher_sha256')!=source['input_sha256'][SOURCE_CONTROLLER]
            or launch.get('watchdog_sha256')!=source['input_sha256']['scripts/supervise_lm_payloads.py']
            or ended.get('passed') is not True or ended.get('all_pins_unchanged_after') is not True
            or ended.get('controller_returncode')!=0 or ended.get('stop_reason') is not None
            or ended.get('owned_descendants_remaining_at_exit')!=[]
            or any(ended.get(key+'_sha256')!=seals[key] for key in ['launch','summary','raw'])):
        raise ValueError('Clean successful actual execution and immutable artifacts required')
    before,after=launch['resources_before'],ended['resources_after']
    numbers=[before['MemAvailable_bytes'],before['owned_RSS_bytes'],after['MemAvailable_bytes'],after['owned_RSS_bytes'],ended['aggregate_RSS_peak_bytes']]
    if (not all(math.isfinite(n) and n>=0 for n in numbers)
            or numbers[0]<ENVELOPE_LIMITS['prelaunch_MemAvailable_bytes'] or numbers[2]<ENVELOPE_LIMITS['live_MemAvailable_bytes']
            or max(numbers[1],numbers[3],numbers[4])>ENVELOPE_LIMITS['RSS_bytes']):
        raise ValueError('Actual narrower runtime memory envelope did not pass')


def append_references(prior,source):
    """Preserve four accepted owners and append only the exact SPRY2 pair."""
    if ([r['event'] for r in prior]!=list(NAMES[:4]) or source.get('passed') is not True
            or source.get('source_cell_isoform_resolved') is not False):
        raise ValueError('Exact prior owner order and passed unresolved-source reference required')
    facts=source['facts'];rna,protein,encoding=[facts[k] for k in ['RNA','protein','encoding']]
    if (rna['accession']!='NM_005842.4' or rna['length']!=2286
            or protein['accession']!='NP_005833.1' or protein['length']!=315
            or encoding['table1_CDS_equals_annotation_and_separate_protein'] is not True
            or encoding['RNA_and_protein_equal_MANE'] is not True):
        raise ValueError('Exact complete SPRY2 reference encoding gate required')
    refs=[{**r,'counts':dict(r['counts'])} for r in prior]
    for name,kind,record,count_key,hash_key in [
        ('SPRY2_RNA','RNA',rna,'base_counts','RNA_U_sha256'),
        ('SPRY2_protein','protein',protein,'AA_counts','sha256')]:
        refs.append({'event':name,'kind':kind,'reference':record['accession'],'length':record['length'],
                     'counts':dict(record[count_key]),'sequence_sha256':record[hash_key]})
    for ref in refs:
        expected='RNA' if ref['event'].endswith('_RNA') else 'protein'
        if (ref['kind']!=expected or type(ref['length']) is not int or ref['length']<=0
                or sum(ref['counts'].values())!=ref['length']
                or any(type(n) is not int or n<0 for n in ref['counts'].values())
                or (expected=='RNA' and set(ref['counts'])!=set('ACGU'))
                or (expected=='protein' and not set(ref['counts'])<=set('ACDEFGHIKLMNPQRSTVWY'))
                or not re.fullmatch('[0-9a-f]{64}',ref['sequence_sha256'])):
            raise ValueError('Finite integer reference composition/identity required')
    return refs


def objective_scale(reference):
    return reference['length'] if reference['kind']=='RNA' else 1


def requests(rates):
    from vhcell.biosynthesis import mass_flux_from_mol_s
    rates=np.asarray(rates,dtype=float)
    if rates.shape!=(6,) or not np.isfinite(rates).all() or np.any(rates<0):
        raise ValueError('Six independent nonnegative mol-equivalent/s rates required')
    return np.asarray([mass_flux_from_mol_s(float(x),dry_mass_pg=DRY_MASS_PG) for x in rates])


def ledger(references,amounts):
    """Factorized ledger: each own birth amount multiplies its own exact vector."""
    amounts=np.asarray(amounts,dtype=float)
    if ([r['event'] for r in references]!=list(NAMES) or amounts.shape!=(6,)
            or not np.isfinite(amounts).all() or np.any(amounts<0)):
        raise ValueError('Six independently owned finite birth amounts required')
    vectors=[]
    for ref in references:
        if ref['kind']=='RNA':vectors.append({'NTP':ref['counts'],'PPi':ref['length']-1})
        else:vectors.append({'AA':ref['counts'],'charging_ATP_to_AMP':ref['length'],
                             'elongation_GTP_to_GDP':2*(ref['length']-1)})
    return {'event_order':list(NAMES),'birth_mol':amounts.tolist(),'per_event':vectors,
             'rule':'Multiply each vector only by its own mol-equivalent births; no RNA/protein pairing or processing credit.'}


def admissions(certificate,rates,ceiling):
    """Check all requests in mmol-event/gDW/h on ONE common six-axis basis."""
    from vhcell.joint_resources import joint_flux_witness
    rates,ceiling=np.asarray(rates,float),np.asarray(ceiling,float)
    if (rates.shape!=(6,10,6) or ceiling.shape!=(6,)
            or not np.isfinite(rates).all() or not np.isfinite(ceiling).all()
            or np.any(rates<0) or np.any(ceiling<0)):
        raise ValueError('Exactly six source cases and independent ceiling rates required')
    controls=[np.zeros(6),*[np.eye(6)[i]*ceiling for i in range(6)]]
    checks=[joint_flux_witness(certificate,q,include_fluxes=False)
            for q in [ceiling,*controls,*rates.reshape(-1,6)]]
    good=[x for x in checks if x['admitted']]
    return {'passed':len(good)==len(checks),'witnesses':len(checks),
        'continuous_weights':checks[0].get('endpoint_weights'),
        'maximum_weight_sum':max((x['sum_endpoint_weights'] for x in good),default=0.),
        'maximum_balance_residual':max((x['maximum_balance_residual'] for x in good),default=0.),
        'maximum_incremental_balance_per_event':max((max(x['incremental_balance_per_event']) for x in good),default=0.),
        'first_failure':next(({'index':i,'report':x} for i,x in enumerate(checks) if not x['admitted']),None)}


def journal_budget(columns,block_bytes=4096):
    """Reserve every returned zero/peak array, independent of compression."""
    if len(columns)!=2 or any(type(n) is not int or not 0<n<65536 for n in columns):
        raise ValueError('Two bounded actual common-operator column counts required')
    if type(block_bytes) is not int or block_bytes<=0:raise ValueError('Positive filesystem block size required')
    vectors=0;allocated=0
    for n in columns:
        header=io.BytesIO()
        np.lib.format.write_array_header_1_0(header,{'descr':'<f8','fortran_order':False,'shape':(n,)})
        length=len(header.getvalue())+8*n
        vectors+=12*length;allocated+=12*((length+block_bytes-1)//block_bytes)*block_bytes
    total=vectors+65536
    allocated+=65536+15*(block_bytes-1)+block_bytes  # Fifteen JSONs and directory.
    if max(total,allocated)>2097152:raise ValueError('Full returned-endpoint journal would exceed2MiB before LP')
    return {'vectors':vectors,'metadata':65536,'logical':total,'allocated_upper':allocated,'total':max(total,allocated)}


def other_reservation(policy):
    if set(policy['open_phases'])!={'six_owner_resources','six_owner_independent_review'}:
        raise ValueError('Only resource and independent review allowances remain open')
    value=policy['open_phases']['six_owner_independent_review']['remaining_bytes']
    if not 0<=value<=16384:raise ValueError('Independent review allowance')
    return value


def reserved_bounds(visible,free,code,raw,journal,other,reserve,extra=0):
    if not 0<=code+extra<=131072 or not 0<=raw<=65536 or not 0<=journal<=2097152 or extra<0:
        raise ValueError('Complete code/raw/journal phase cap')
    remaining=131072-code-extra+65536-raw+other
    # A pending file is absent from visible/free but already deducted from
    # remaining code. Add its actual bytes on both sides of the forecast.
    return visible+extra+reserve+remaining,free-extra-reserve-remaining-(2097152-journal)


def check_memory(memory,rss,*,prelaunch=False):
    floor=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
    if memory<floor or rss>LIMITS['RSS_bytes']:
        raise RuntimeError('Registered resource memory/RSS envelope')


def journal_usage(prefix,cap):
    prefix=Path(prefix)
    if prefix.is_symlink():raise ValueError('Private journal alias forbidden')
    if not prefix.exists():return 0
    s=prefix.stat()
    if not prefix.is_dir() or s.st_uid!=1000 or s.st_mode&0o777!=0o700:raise ValueError('Owned private directory700 required')
    logical=0;allocated=s.st_blocks*512
    for p in prefix.iterdir():
        s=p.stat()
        if p.is_symlink() or not p.is_file() or s.st_uid!=1000 or s.st_nlink!=1 or s.st_mode&0o777!=0o600:
            raise ValueError('Owned private regular files600 required')
        logical+=s.st_size;allocated+=s.st_blocks*512
    total=max(logical,allocated)
    if total>cap:raise ValueError('Private journal logical/allocated cap')
    return total


def verify_source_journal(summary):
    record=summary.get('full_state_journal',{})
    expected={*(n+'.npy' for n in CONDITIONS),'species.json'}
    if record.get('path')!=str(SOURCE_FULL) or set(record.get('inventory',{}))!=expected or not SOURCE_FULL.is_dir():
        raise ValueError('Complete immutable returned full-state journal required')
    journal_usage(SOURCE_FULL,1048576)
    if {p.name for p in SOURCE_FULL.iterdir()}!=expected:raise ValueError('Source journal file layout changed')
    for name,facts in record['inventory'].items():
        p=SOURCE_FULL/name
        if p.stat().st_size!=facts['bytes'] or digest(p)!=facts['sha256']:raise ValueError('Source full-state bytes changed')
    # Allocated blocks are a resource measurement, not a byte-identity field.
    metadata=read(SOURCE_FULL/'species.json')
    if (metadata.get('shape')!=[10,1202] or metadata.get('times')!=list(TIMES)
            or len(metadata.get('species',[]))!=1202 or len(set(metadata['species']))!=1202):
        raise ValueError('Full source coordinate/grid identity changed')


def resources(plan,extra=0,*,prelaunch=False):
    """Current complete-phase bounds, including the other open reservations."""
    verify({PHASE:PHASE_SHA})
    output=ROOT/OUT;policy=read(ROOT/PHASE)
    code=sum((ROOT/n).stat().st_size for n in CODE_FILES if (ROOT/n).is_file())
    raw=(output/'basis.npz').stat().st_size if (output/'basis.npz').is_file() else 0
    journal=journal_usage(JOURNAL,2097152)
    reserve=policy['reserved_future_output_bytes']
    visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    upper,lower=reserved_bounds(visible,free,code,raw,journal,other_reservation(policy),reserve,extra)
    registered=policy['resource_job_RAM_profile']
    if any(registered[k]!=LIMITS[k] for k in ['RSS_bytes','prelaunch_MemAvailable_bytes','live_MemAvailable_bytes']):
        raise ValueError('Resource runtime envelope differs from registered budget')
    memory=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024
    check_memory(memory,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,prelaunch=prelaunch)
    if upper>=1073741824 or lower<=1073741824:
        raise RuntimeError('Code/raw/journal/project/free/memory/RSS guard')
    return {'code_bytes':code+extra,'raw_bytes':raw,'journal_bytes':journal,'project_bytes':visible,
            'root_free_bytes':free,'MemAvailable_bytes':memory,
            'self_peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}


def build_unions(models,references,build_rna_task,build_protein_task):
    """Keep the two final operators, not original or intermediate model cycles."""
    unions={};audits={}
    for context in CONTEXTS:
        union=models.pop(context);audits[context]=[]
        for index,ref in enumerate(references):
            if ref['kind']=='RNA':
                union,audit=build_rna_task(union,ref['counts'],label='SIX_'+str(index),compartment='n')
                audit={'translation_reaction':audit['polymerization_reaction'],**audit}
            else:union,audit=build_protein_task(union,ref['counts'],label='SIX_'+str(index))
            audits[context].append({'event':ref['event'],**audit})
            gc.collect()  # Accepted builders copy; old model cycles are unowned.
        unions[context]=union
    return unions,audits


def pack_basis(contexts,metadata=None):
    """One common baseline plus six peaks/context; lossless sparse float64."""
    payload={'contexts':np.asarray(sorted(contexts),dtype='S32')}
    if metadata is not None:
        payload['metadata']=np.frombuffer(json.dumps(metadata,separators=(',',':'),allow_nan=False).encode(),dtype='u1')
    for index,name in enumerate(sorted(contexts)):
        matrix=np.asarray(contexts[name],dtype='<f8')
        if (not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,31}',name) or matrix.ndim!=2
                or matrix.shape[0]!=7 or not 0<matrix.shape[1]<65536 or not np.isfinite(matrix).all()):
            raise ValueError('Seven exact finite basis vectors/context required')
        mask=(matrix!=0)|np.signbit(matrix)  # Preserve even negative-zero bits.
        rows,columns=np.nonzero(mask);key='c'+str(index)
        payload.update({key+'_shape':np.asarray(matrix.shape,dtype='<u4'),
            key+'_ptr':np.r_[0,np.cumsum(np.bincount(rows,minlength=7))].astype('<u4'),
            key+'_idx':columns.astype('<u2'),key+'_data':matrix[rows,columns]})
    output=io.BytesIO();np.savez_compressed(output,**payload);body=output.getvalue()
    if len(body)>65536:raise ValueError('Lossless sparse basis exceeds registered raw64KiB cap; retain private journal')
    return body


def unpack_basis(body):
    result={}
    with np.load(io.BytesIO(body),allow_pickle=False) as saved:
        names=[x.decode('ascii') for x in saved['contexts']]
        if names!=sorted(set(names)):raise ValueError('Distinct ordered contexts required')
        expected={'contexts'}|({'metadata'} if 'metadata' in saved.files else set())
        for i,name in enumerate(names):
            key='c'+str(i);expected.update(key+x for x in ['_shape','_ptr','_idx','_data'])
            shape,ptr,idx,data=[saved[key+x] for x in ['_shape','_ptr','_idx','_data']]
            if (shape.shape!=(2,) or shape[0]!=7 or not 0<shape[1]<65536 or ptr.shape!=(8,)
                    or ptr[0]!=0 or ptr[-1]!=len(data) or len(idx)!=len(data)
                    or np.any(np.diff(ptr.astype('i8'))<0) or np.any(idx>=shape[1]) or not np.isfinite(data).all()):
                raise ValueError('Malformed exact sparse basis')
            dense=np.zeros(tuple(shape),dtype='<f8')
            for row in range(7):
                columns=idx[ptr[row]:ptr[row+1]]
                if np.any(np.diff(columns.astype('i8'))<=0):raise ValueError('Unique sorted sparse indices required')
                dense[row,columns]=data[ptr[row]:ptr[row+1]]
            result[name]=dense
        if set(saved.files)!=expected:raise ValueError('Unexpected sparse members')
    return result


def intake(plan):
    """Authenticate both accepted chemistry and successful expression closures."""
    verify(plan['input_sha256']);verify(CLOSED_PINS)
    old=read(ROOT/OLD);source=read(input_path(plan['expression_plan']));envelope=read(ROOT/SOURCE_ENVELOPE)
    if plan['expression_directory']!=source.get('run_directory'):
        raise ValueError('Use the canonical registered expression run, not a remapped trace')
    inherited=dict(old['input_sha256'])
    def inherit(pins):
        for name,checksum in pins.items():
            if name in inherited and inherited[name]!=checksum:raise ValueError('Inherited pin conflict')
            inherited[name]=checksum
    inherit(source['input_sha256']);inherit(envelope['input_sha256'])
    for path in [SOURCE_CLOSURE,ENV_CLOSURE]:
        inherit({name:checksum for name,size,checksum in read(ROOT/path)['REMOTE_entries']})
    verify(inherited)
    directory=input_path(plan['expression_directory']);summary=read(directory/'summary.json')
    manifest=read(directory/'manifest.json');raw=directory/'raw.npz'
    if digest(raw)!=summary['raw_sha256'] or raw.stat().st_size!=30708:raise ValueError('Expression raw seal changed')
    with np.load(raw,allow_pickle=False) as saved:
        rates,births,ceiling=validate_expression(source,summary,manifest,saved,digest(input_path(plan['expression_plan'])))
    review=read(input_path(plan['expression_review']))
    if (review.get('passed') is not True or review.get('raw_sha256')!=digest(raw)
            or review.get('summary_sha256')!=digest(directory/'summary.json')
            or review.get('protocol_sha256')!=digest(input_path(plan['expression_plan']))
            or review.get('envelope_sha256')!=ENVELOPE_SHA or review.get('rates_replayed')!=360
            or any(not math.isfinite(x) or not 0<=x<=1 for x in review.get('errors',{}).values())):
        raise ValueError('Independent saved review must authenticate this successful source run')
    verify_source_journal(summary)
    exit_record=read(input_path(plan['expression_exit']));launch=read(input_path(plan['expression_launch']))
    validate_execution(source,envelope,launch,exit_record,{'source':digest(input_path(plan['expression_plan'])),
        'envelope':digest(ROOT/SOURCE_ENVELOPE),'launch':digest(input_path(plan['expression_launch'])),
        'summary':digest(directory/'summary.json'),'raw':digest(raw)})
    for pins in [launch['approval_sha256'],launch['source_approval_sha256']]:
        verify(pins)
        if any(read(input_path(n)).get('passed') is not True for n in pins):raise ValueError('Both approval chains must pass')
        inherit(pins)
    for scope,path in [('durable_phase_files',SOURCE_CLOSURE),('envelope_durable_files',ENV_CLOSURE)]:
        expected={n for n,size,h in read(ROOT/path)['REMOTE_entries']}|{path}
        if set(launch.get(scope,[]))!=expected or len(launch[scope])!=len(expected):raise ValueError('Actual controller phase inventory differs')
    verify(inherited)
    prior=load(ROOT/'scripts/run_pten_dusp6_resources.py','accepted_four_owner')
    references=prior.reference_contracts(*[read(ROOT/n) for n in prior.REFERENCE_PATHS])
    if references!=old['references']:raise ValueError('Accepted four-owner references changed')
    references=append_references(references,read(ROOT/'results/spry2_reference_encoding_v1.json'))
    return references,rates,births,ceiling,inherited


def prepare(arguments):
    """Metadata-only; unavailable until expression AND independent replay pass."""
    names={key:str(input_path(getattr(arguments,key)).relative_to(ROOT)) for key in
        ['expression_plan','expression_directory','expression_review','expression_exit','expression_launch']}
    plan={'schema':'six_owner_resources_v1','status':'DRAFT','registered_UTC':datetime.now(timezone.utc).isoformat(),
        **names,'contexts':CONTEXTS,'events':EVENTS,'dry_mass_pg':100,'output':OUT,
        'code_cap':131072,'raw_cap':65536,'journal_cap':2097152,'limits':LIMITS,
        'policy':'One common6-task operator/context and first feasible zero background; joint sum(q/achieved_endpoint)<=1 plus full-primal/incremental/literal-zero checks. RNA objective=L; protein=1. Only MAR13082/MAR10062 fixed0.',
        'chemistry':'Accepted nuclear5PPP reference RNA-body and cytoplasmic native charged-tRNA ORF costs. Reference assignments are hypotheses, no cell isoform/fraction, processing/recycling credits or feedback.',
        'scope':'100pg reference conversion only; achieved endpoints not exact capacity optima. All6original zero/peak vectors validated before common-basis retention. No new expression or experimental validation.',
        'preservation':'Every exposed endpoint zero/peak persisted in fresh bounded private journal before certification/compression. Oversized durable compression fails closed without pruning/retry. Internal unreturned helper arrays unavailable.'}
    plan['input_sha256']={name:digest(input_path(name)) for name in sorted(required_inputs(plan))}
    require_plan({**plan,'status':'FROZEN'});intake(plan)
    destination=input_path(arguments.prepare)
    if str(destination.relative_to(ROOT))!='models/three_gene_resource_draft_v1.json':raise ValueError('Exact first draft path required')
    body=(json.dumps(plan,separators=(',',':'))+'\n').encode();resources(plan,len(body))
    with destination.open('xb') as stream:stream.write(body)
    print(json.dumps({'draft_sha256':digest(destination),'no_model_or_LP_calls':True}))


def run(protocol,expected):
    plan=read(protocol);require_plan(plan)
    if digest(protocol)!=expected:raise ValueError('Root-reviewed exact protocol digest required')
    references,rates,births,ceiling,inherited=intake(plan)
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CPU,(600,600))
    if resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):raise ValueError('Inherited core0 required')
    output=ROOT/OUT
    if output.exists() or output.is_symlink() or JOURNAL.exists() or JOURNAL.is_symlink():raise ValueError('Fresh once-only paths required')
    def guard(extra=0,*,prelaunch=False):
        if digest(protocol)!=expected:raise ValueError('Protocol changed')
        verify(plan['input_sha256']);verify(inherited)
        verify_source_journal(read(input_path(plan['expression_directory'])/'summary.json'))
        return resources(plan,extra,prelaunch=prelaunch)
    def dump(path,record):
        body=(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n').encode()
        if path.parent==JOURNAL:
            metadata=sum(p.stat().st_size for p in JOURNAL.glob('*.json'))
            if metadata+len(body)>65536:raise ValueError('Private metadata64KiB cap')
        else:guard(len(body))
        with path.open('xb') as stream:stream.write(body);stream.flush();os.fsync(stream.fileno())
        os.chmod(path,0o600)
    before=guard(prelaunch=True);output.mkdir(mode=0o700)
    dump(output/'manifest.json',{'protocol_sha256':expected,'input_sha256':plan['input_sha256'],'resources_before':before})
    started=time.monotonic();result={'passed':False,'failure':None,'protocol_sha256':expected,'contexts':{}}
    try:
        from cobra.util.array import create_stoichiometric_matrix
        from vhcell.biosynthesis import build_protein_task,capacity_endpoints
        from vhcell.rna_biosynthesis import build_rna_task
        from vhcell.joint_resources import prepare_joint_certificate
        loader=load(ROOT/'scripts/run_pten_coupling.py','accepted_native_contexts');models,medium=loader.load_models()
        unions,audits=build_unions(models,references,build_rna_task,build_protein_task)
        del models
        budget=journal_budget([len(unions[n].reactions) for n in CONTEXTS],os.statvfs(JOURNAL.parent).f_frsize);guard()
        if (os.getuid()!=1000 or JOURNAL.parent.is_symlink() or JOURNAL.parent.resolve()!=JOURNAL.parent
                or JOURNAL.parent.stat().st_uid!=1000):
            raise ValueError('Owned nonsymlink persistent journal parent required')
        JOURNAL.mkdir(mode=0o700)
        dump(JOURNAL/'manifest.json',{'protocol_sha256':expected,'column_counts':{n:len(unions[n].reactions) for n in CONTEXTS},'budget':budget})
        basis={};metadata={}
        for context in CONTEXTS:
            union=unions.pop(context);ids=[r.id for r in union.reactions]
            matrix=create_stoichiometric_matrix(union,array_type='lil').tocsr();matrix.sort_indices()
            bounds=np.asarray([r.bounds for r in union.reactions]);endpoints=[]
            dump(JOURNAL/(context+'_audits.json'),audits[context])
            for index,(ref,audit) in enumerate(zip(references,audits[context])):
                guard();print('Solving6-owner endpoint:',context,ref['event'],flush=True)
                with union:
                    for j,other_audit in enumerate(audits[context]):
                        if j!=index:
                            for key in ['translation_reaction','delivery_reaction']:union.reactions.get_by_id(other_audit[key]).bounds=(0,0)
                    endpoint=capacity_endpoints(union,audit,objective_scale=objective_scale(ref),compute_upper_bound=ref['kind']=='RNA')
                # Preserve all exposed arrays BEFORE the joint certificate.
                for kind,key in [('zero','_zero_fluxes'),('peak','_capacity_fluxes')]:
                    if key in endpoint:
                        path=JOURNAL/(context+'_'+str(index)+'_'+kind+'.npy')
                        with path.open('xb') as stream:
                            np.save(stream,np.asarray(endpoint[key],dtype='<f8'),allow_pickle=False);stream.flush();os.fsync(stream.fileno())
                        os.chmod(path,0o600)
                public={k:v for k,v in endpoint.items() if not k.startswith('_')}
                dump(JOURNAL/(context+'_'+str(index)+'.json'),public);guard()
                if endpoint['capacity'] is None or endpoint['capacity']<=0:raise ValueError('Resolved positive endpoint unavailable: '+ref['event'])
                if ids!=[r.id for r in union.reactions] or not np.array_equal(bounds,np.asarray([r.bounds for r in union.reactions])):
                    raise ValueError('Temporary endpoint bounds/order were not restored')
                endpoints.append(endpoint)
            certificate=prepare_joint_certificate(endpoints,matrix,bounds)
            basis[context]=np.vstack([certificate['_baseline'],*[e['_capacity_fluxes'] for e in endpoints]])
            metadata[context]={'audits':audits[context],'shape':list(matrix.shape),
                'reaction_order_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                'metabolite_order_sha256':hashlib.sha256(json.dumps([m.id for m in union.metabolites],separators=(',',':')).encode()).hexdigest(),
                'bounds_f64_sha256':hashlib.sha256(bounds.astype('<f8').tobytes()).hexdigest(),
                'CSR_sha256':hashlib.sha256(matrix.data.astype('<f8').tobytes()+matrix.indices.astype('<u4').tobytes()+matrix.indptr.astype('<u4').tobytes()).hexdigest()}
            admitted=admissions(certificate,np.asarray([[requests(row) for row in case] for case in rates]),requests(ceiling))
            result['contexts'][context]={'capacities':[e['capacity'] for e in endpoints],**admitted}
            del union;gc.collect()
        raw=pack_basis(basis,metadata)
        guard()
        with (output/'basis.npz').open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        result['passed']=all(x['passed'] for x in result['contexts'].values())
    except Exception as error:result['failure']={'type':type(error).__name__,'message':str(error)}
    try:result['resources_after']=guard();result['all_pins_unchanged_after']=True
    except Exception as error:result.update(passed=False,integrity_or_resource_failure=str(error))
    journal={}
    if JOURNAL.exists():
        for path in JOURNAL.iterdir():
            if (path.is_symlink() or not path.is_file() or path.stat().st_uid!=1000
                    or path.stat().st_nlink!=1 or path.stat().st_mode&0o777!=0o600):
                raise ValueError('Private returned-journal ownership/mode violated')
            journal[path.name]={'bytes':path.stat().st_size,'sha256':digest(path)}
    result.update(journal_path=str(JOURNAL),journal=journal,elapsed_seconds=time.monotonic()-started,
        artifact_sha256={p.name:digest(p) for p in output.iterdir() if p.is_file()},
        references=[{k:r[k] for k in ['event','reference','length','sequence_sha256']} for r in references],
        cost_vectors=ledger(references,np.zeros(6))['per_event'],final_birth_mol=births[:,-1].tolist(),
        new_expression_calls=0,metabolic_feedback=False,experimental_validation=False,source_cell_isoform_assigned=False)
    dump(output/'summary.json',result)
    print(json.dumps({'passed':result['passed'],'summary_sha256':digest(output/'summary.json')}),flush=True)
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare');parser.add_argument('--run');parser.add_argument('--sha256')
    for key in ['expression-plan','expression-directory','expression-review','expression-exit','expression-launch']:parser.add_argument('--'+key)
    arguments=parser.parse_args()
    if arguments.prepare:prepare(arguments)
    elif arguments.run and arguments.sha256:raise SystemExit(run(input_path(arguments.run),arguments.sha256))
    else:parser.error('Use metadata-only --prepare or exact frozen --run/--sha256')
