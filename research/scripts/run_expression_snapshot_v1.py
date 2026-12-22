"""Frozen saved-state birth-law audit; no ODE, LP, HTTP or target access."""
import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from vhcell.expression_snapshot import (ELIGIBLE_INDICES,FLAG_BITS,IDENTITY_LIMITS,assess,
    compile_births,eligible_owners,event_orders,replay)

PHASE='expression_snapshot_v1';RUN_DIRECTORY='runs/'+PHASE
PRIVATE=Path('/home/ubuntu/.cache/vhcell-expression-snapshot-v1');PRIVATE_CAP=1048576
SOURCE='data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
SOURCE_PLAN='models/four_gene_expression_v1.json';SOURCE_SUMMARY='runs/four_gene_expression_v1/summary.json'
SOURCE_REVIEW='results/four_gene_expression_saved_review_v1.json'
SOURCE_CLOSURE='results/four_gene_expression_preservation_v1.json'
SOURCE_LAUNCH='runs/four_gene_expression_v1_launch.json';SOURCE_EXIT='runs/four_gene_expression_v1_exit.json'
SOURCE_FULL=Path('/home/ubuntu/.cache/vhcell-four-gene-expression-v1')
REGISTRY='results/expression_birth_registry_v1.json';MANE='results/mane_sequence_audit.json'
MATH_HELPER='scripts/replay_pancreas_saved_v2.py';POLICY='results/resource_budget_phase_v40.json'
CONDITIONS=('no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight','EGF_1nM_SPRY2_TCoff','EGF_1nM_SPRY2_TCoff_tight')
TIMES=(0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.)
OLD_NAMES=('PTEN_RNA','PTEN_protein','DUSP6_RNA','DUSP6_protein','SPRY2_RNA','SPRY2_protein','PIK3C2A_RNA','PIK3C2A_protein')
OLD_REACTIONS=('vTC102','vTL102','vTC92','vTL92','vTC68','vTL68','vTC81','vTL81')
APPROVALS=('results/expression_snapshot_root_review_v1.json','results/expression_snapshot_prelaunch_review_v1.json')
FIXED_PINS={POLICY:'d9fe7855067aa55328ffd9ec227a542780eea9d1953bab959da60a49024df17c',
    SOURCE:'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    SOURCE_PLAN:'b492bcb6ee3c9942ab257f892339acee23a00f4418f76830438ef24de2faa97e',
    SOURCE_SUMMARY:'69b27805ec4035808fce1be77f223d0942d3ddf5713a285b8f41c85316516860',
    SOURCE_REVIEW:'8cf449d44a2210b503ae59ba84af89bc45f61310a3c98a1d3b1b88334be246ce',
    SOURCE_CLOSURE:'f8219971d816482c927b4697029874288cdf39406400985c8e2b56854320b868',
    SOURCE_LAUNCH:'3ffcd13108aaa4a314d45b8d96dd23c2bc0a4614437514f8b635760c007da3a4',
    SOURCE_EXIT:'76e987b68629c89eaf5ce0fb717f21fce97a371bf9ece50ac1d18e525777d321',
    REGISTRY:'43f896582f635ab14984197958e3eb37720c135dd159210f98489181c0af36f4',
    MANE:'d26e5eaeca07b06143e9094cb577bf9e8dea7bb25f13c27f4ec2085ff26b49f9',
    'src/vhcell/expression_registry.py':'3ff8f25327e1007237bf561e436359c2a93f072a78016dc1faaa6a0099216c6a',
    MATH_HELPER:'f14f21e80f115da5e93a5227b70d4c3f0078c4692dc4f35d793d6da9eeab7554'}
INPUTS=(*FIXED_PINS,'runs/four_gene_expression_v1/manifest.json','src/vhcell/__init__.py',
    'models/expression_snapshot_draft_v1.json',
    'code_history/expression_snapshot_prelaunch_v1.patch.gz',
    'src/vhcell/expression_snapshot.py','tests/test_expression_snapshot.py',
    'scripts/run_expression_snapshot_v1.py','tests/test_expression_snapshot_worker_v1.py',
    'docs/EXPRESSION_SNAPSHOT_PLAN.md','scripts/launch_source_audit_v1.py',
    'tests/test_source_audit_launcher_v1.py','code_history/review_expression_snapshot_root_v1.py',
    'scripts/run_python.py','scripts/supervise_lm_payloads.py','requirements.lock.txt')
LIMITS={'CPU_seconds':60,'child_wall_seconds':90,'whole_wall_seconds':120,'RSS_bytes':536870912,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def body(value):return (json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def contracts():
    """Static reference/event metadata only; no saved trajectory is opened."""
    for name in (REGISTRY,MANE):
        if digest(ROOT/name)!=FIXED_PINS[name]:raise ValueError('Static source/reference pin changed')
    registry=read(ROOT/REGISTRY);owners=eligible_owners(registry,read(ROOT/MANE))
    events,selected=event_orders(registry,owners)
    if (tuple(o['index'] for o in owners)!=ELIGIBLE_INDICES or len(events)!=278 or len(selected)!=80
            or tuple(e['name'] for e in selected[:8])!=OLD_NAMES
            or tuple(e['reaction'] for e in selected[:8])!=OLD_REACTIONS):
        raise ValueError('Exact eligible40/all278/selected80 identities required')
    indices=[next(i for i,e in enumerate(events) if e['reaction']==s['reaction']) for s in selected]
    return {'owners':owners,'columns':events,'selected_columns':indices,'selected_events':selected,
        'flag_bits':dict(FLAG_BITS),'identity_limits':IDENTITY_LIMITS}


def profile_contract():
    c=contracts()
    return {'schema':PHASE,'run_directory':RUN_DIRECTORY,'limits':dict(LIMITS),
        'private_journal':{'path':str(PRIVATE),'maximum_bytes':PRIVATE_CAP},'maximum_code_bytes':163840,
        'project_output_caps':{'manifest.json':8192,'summary.json':16384},
        'contract_sha256':hashlib.sha256(body(c)).hexdigest(),
        'eligible_gene_order':[o['gene'] for o in c['owners']],
        'selected_event_order':[e['reaction'] for e in c['selected_events']],
        'columns':278,'selected_columns':80,'conditions':list(CONDITIONS),'times':list(TIMES),
        'source_protocol':SOURCE_PLAN,'source_saved_review':SOURCE_REVIEW,
        'quantity':'Signed literal native reaction extent *1e-9 mol/s; original compartment retained.',
        'flag_bits':dict(FLAG_BITS),'global_gate':'No arithmetic or nonfinite value in any278; selected80 rates and actual species inputs nonnegative; finite unselected negatives diagnostic.',
        'no_new_counters':True,'scope':IDENTITY_LIMITS}


def require_plan(plan,frozen=True):
    if (any(plan.get(k)!=v for k,v in profile_contract().items())
            or set(plan.get('input_sha256',{}))!=set(INPUTS) or plan.get('status') not in ('DRAFT','FROZEN')
            or not isinstance(plan.get('phase_files'),list)
            or len(set(plan['phase_files']))!=len(plan['phase_files'])
            or any(Path(n).is_absolute() or '..' in Path(n).parts for n in plan['phase_files'])
            or not {RUN_DIRECTORY+'/manifest.json',RUN_DIRECTORY+'/summary.json'}<=set(plan['phase_files'])):
        raise ValueError('Exact source snapshot contract and complete phase inventory required')
    if frozen and (plan['status']!='FROZEN' or set(plan.get('approval_sha256',{}))!=set(APPROVALS)):
        raise ValueError('Frozen root/peer approved snapshot required')


def _input(name):
    p=ROOT/name
    if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(ROOT):
        raise ValueError('Canonical regular project input required: '+name)
    return p


def inherited_pins():
    source=read(ROOT/SOURCE_PLAN);parent=read(ROOT/source['parent_V5_protocol'])
    closure=read(ROOT/SOURCE_CLOSURE)
    if closure.get('preservation_passed') is not True or closure.get('source_numerical_passed') is not True:
        raise ValueError('Closed accepted source required')
    combined={}
    # Historical DRAFT contents remain authenticated bytes, not active instructions.
    for pins in (source['input_sha256'],source['approval_sha256'],parent['input_sha256'],
            {n:h for n,size,h in closure['entries']}):
        for name,h in pins.items():
            if name in combined and combined[name]!=h:raise ValueError('Inherited pin conflict')
            combined[name]=h
    return combined


def authenticate(plan):
    if any(plan['input_sha256'].get(n)!=h for n,h in FIXED_PINS.items()):raise ValueError('Fixed source pin changed')
    # Authenticate source JSON bytes before following their registered paths.
    for name,h in plan['input_sha256'].items():
        if digest(_input(name))!=h:raise ValueError('Pinned snapshot input changed: '+name)
    pins=inherited_pins()
    for name,h in plan['input_sha256'].items():
        if name in pins and pins[name]!=h:raise ValueError('Direct/inherited pin conflict')
        pins[name]=h
    for name,h in pins.items():
        if digest(_input(name))!=h:raise ValueError('Pinned snapshot input changed: '+name)


def private_inventory(prefix,cap=PRIVATE_CAP,allowed=None):
    prefix=Path(prefix)
    if prefix.is_symlink():raise ValueError('Private directory alias forbidden')
    if not prefix.exists():return {'files':{},'logical_bytes':0,'allocated_bytes':0}
    st=prefix.stat()
    if not prefix.is_dir() or st.st_uid!=os.getuid() or st.st_mode&0o777!=0o700:
        raise ValueError('Owned private directory700 required')
    allowed=allowed or {'rates_mol_s.npy','selected_mol_s.npy','flags.npy','metadata.json'}
    entries={};logical=st.st_size;allocated=st.st_blocks*512
    for p in prefix.iterdir():
        s=p.lstat()
        if (p.name not in allowed or p.is_symlink() or not p.is_file() or s.st_uid!=os.getuid()
                or s.st_mode&0o777!=0o600 or s.st_nlink!=1):raise ValueError('Private regular file600 required')
        entries[p.name]={'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'sha256':digest(p)}
        logical+=s.st_size;allocated+=s.st_blocks*512
    if max(logical,allocated)>cap:raise ValueError('Private logical/allocated cap')
    return {'files':entries,'logical_bytes':logical,'allocated_bytes':allocated}


def create_journal(prefix):Path(prefix).mkdir(mode=0o700)


def private_write(prefix,name,payload,guard=lambda:None):
    guard();observed=private_inventory(prefix);prefix=Path(prefix)
    if name not in {'rates_mol_s.npy','selected_mol_s.npy','flags.npy','metadata.json'}:
        raise ValueError('Registered private output required')
    block=os.statvfs(prefix).f_frsize
    # Reserve one directory block and rounded payload before exclusive creation.
    if max(observed['logical_bytes']+len(payload)+block,
            observed['allocated_bytes']+((len(payload)+block-1)//block)*block+block)>PRIVATE_CAP:
        raise ValueError('Returned bytes cannot fit private journal')
    with os.fdopen(os.open(prefix/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:
        f.write(payload);f.flush();os.fsync(f.fileno())
    private_inventory(prefix);guard()


def save_private_array(prefix,name,array,guard=lambda:None):
    array=np.asarray(array)
    if array.dtype.kind not in 'biufc' or array.nbytes>PRIVATE_CAP:
        raise ValueError('Bounded numeric array required; object serialization forbidden')
    stream=io.BytesIO();np.lib.format.write_array(stream,array,version=(1,0),allow_pickle=False)
    private_write(prefix,name,stream.getvalue(),guard)


def verify_projection_hashes(rates,expected):
    a=np.asarray(rates)
    if a.shape!=(6,10,80) or set(expected)!=set(CONDITIONS):raise ValueError('Exact selected80/six-case rate grid required')
    for name,values in zip(CONDITIONS,a):
        if hashlib.sha256(values[:,:8].astype('<f8').tobytes(order='C')).hexdigest()!=expected[name]:
            raise ValueError('Accepted eight-rate projection changed: '+name)


def source_inventory():
    return private_inventory(SOURCE_FULL,allowed={'species.json',*(n+'.npy' for n in CONDITIONS)})


def intake(plan):
    """Authenticate and read accepted states only after the frozen run gate."""
    authenticate(plan);source=read(ROOT/SOURCE_PLAN);summary=read(ROOT/SOURCE_SUMMARY)
    review=read(ROOT/SOURCE_REVIEW);launch=read(ROOT/SOURCE_LAUNCH);ended=read(ROOT/SOURCE_EXIT)
    command=[str(ROOT/'.venv/bin/python'),'-B',str(ROOT/'scripts/run_python.py'),'-B',
        str(ROOT/'scripts/run_four_gene_expression_v1.py'),'--run',SOURCE_PLAN,'--sha256',FIXED_PINS[SOURCE_PLAN]]
    if (source.get('schema')!='four_gene_expression_v1' or source.get('status')!='FROZEN'
            or source.get('times')!=list(TIMES) or [c['name'] for c in source['conditions']]!=list(CONDITIONS)
            or [c['transcription_off'] for c in source['conditions']]!=[False]*4+[True]*2
            or [(e['name'],e['reaction']) for e in source['events']]!=list(zip(OLD_NAMES,OLD_REACTIONS))
            or launch.get('command')!=command or launch.get('approval_sha256')!=source['approval_sha256']
            or launch.get('protocol_sha256')!=FIXED_PINS[SOURCE_PLAN] or launch.get('source_only') is not True
            or ended.get('passed') is not True or ended.get('controller_returncode')!=0
            or ended.get('stop_reason') is not None or ended.get('owned_descendants_remaining_at_exit')!=[]
            or ended.get('all_input_pins_unchanged') is not True
            or ended.get('launch_sha256')!=FIXED_PINS[SOURCE_LAUNCH]
            or ended.get('summary_sha256')!=FIXED_PINS[SOURCE_SUMMARY]
            or ended.get('protocol_sha256')!=FIXED_PINS[SOURCE_PLAN]
            or ended.get('approval_sha256')!=source['approval_sha256']
            or summary.get('passed') is not True or summary.get('failure') is not None
            or summary.get('all_pins_unchanged_after') is not True
            or summary.get('completed_conditions')!=list(CONDITIONS)
            or review.get('passed') is not True or review.get('rates_replayed')!=480
            or review.get('protocol_sha256')!=FIXED_PINS[SOURCE_PLAN]
            or review.get('summary_sha256')!=FIXED_PINS[SOURCE_SUMMARY]
            or review.get('exit_sha256')!=FIXED_PINS[SOURCE_EXIT]):
        raise ValueError('Complete accepted source execution/review required')
    source_approvals={'results/four_gene_expression_root_review_v1.json','results/four_gene_expression_prelaunch_review_v1.json'}
    if set(source['approval_sha256'])!=source_approvals:raise ValueError('Exact source approvals required')
    for name,h in source['approval_sha256'].items():
        if digest(_input(name))!=h or read(ROOT/name).get('passed') is not True:raise ValueError('Passed source approval changed')
    journal=summary['full_state_journal'];observed=source_inventory()
    if journal.get('path')!=str(SOURCE_FULL) or set(observed['files'])!=set(journal['inventory']):
        raise ValueError('Complete accepted source private inventory required')
    for n,r in observed['files'].items():
        if any(r[k]!=journal['inventory'][n][k] for k in ('bytes','sha256')):raise ValueError('Source journal changed')
    metadata=read(SOURCE_FULL/'species.json');names=metadata['species']
    if (len(names)!=1204 or len(set(names))!=1204 or metadata['shape']!=[10,1204]
            or metadata['times']!=list(TIMES) or metadata['protocol_sha256']!=FIXED_PINS[SOURCE_PLAN]
            or metadata['input_sha256']!=source['input_sha256']
            or names[-8:]!=['cumulative_'+n+'_birth_reference' for n in OLD_NAMES]):
        raise ValueError('Accepted saved-state identities changed')
    arrays=[]
    for name in CONDITIONS:
        a=np.load(SOURCE_FULL/(name+'.npy'),allow_pickle=False)
        if (a.shape!=(10,1204) or a.dtype!=np.dtype('<f8') or not np.isfinite(a).all()
                or metadata['cases'][name]['sha256']!=observed['files'][name+'.npy']['sha256']
                or metadata['cases'][name]['order_matches'] is not True):raise ValueError('Source returned array changed')
        arrays.append(a[:,:1196])
    manifest=read(ROOT/'runs/four_gene_expression_v1/manifest.json')
    if (manifest['protocol_sha256']!=FIXED_PINS[SOURCE_PLAN] or manifest['input_sha256']!=source['input_sha256']
            or manifest['event_records']!=source['events']):raise ValueError('Source manifest changed')
    if source_inventory()!=observed:raise ValueError('Source bytes changed during read')
    return {'names':names[:1196],'values':np.stack(arrays),'conditions':source['conditions'],
        'expected_old_eight_hashes':review['rate_reconstruction_SHA256_by_case'],'source_inventory':observed}


def resources(plan,extra=0,prelaunch=False):
    authenticate(plan);controller=load(ROOT/'scripts/launch_source_audit_v1.py','snapshot_budget')
    inventory=private_inventory(PRIVATE)
    code=sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())+extra
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+extra
    free=shutil.disk_usage(ROOT).free-extra
    memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if rss>LIMITS['RSS_bytes']:raise ValueError('Worker peak RSS cap')
    future=controller.budget_forecast(read(ROOT/POLICY),PHASE,code=code,project=project,free=free,memory=memory,
        private=max(inventory['logical_bytes'],inventory['allocated_bytes']),private_cap=PRIVATE_CAP,prelaunch=prelaunch)
    return {'code_bytes':code,'project_bytes':project,'root_free_bytes':free,'MemAvailable_bytes':memory,
        'private_logical_bytes':inventory['logical_bytes'],'private_allocated_bytes':inventory['allocated_bytes'],
        'self_peak_RSS_bytes':rss,**future}


def write_project(path,value,plan,*,failure_receipt=False):
    payload=body(value)
    if (str(path.relative_to(ROOT)) not in plan['phase_files']
            or len(payload)>plan['project_output_caps'][path.name]
            or sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())+len(payload)>plan['maximum_code_bytes']):
        raise ValueError('Complete source phase/output cap; private evidence preserved')
    # A failed final live probe must not suppress its small diagnostic receipt.
    # Registered output and complete-phase byte caps above still apply.
    if not failure_receipt:resources(plan,len(payload))
    with path.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())


def run(protocol,expected):
    plan=read(protocol);require_plan(plan)
    if digest(protocol)!=expected:raise ValueError('Frozen protocol digest changed')
    def guard(prelaunch=False):
        authenticate(plan)
        if digest(protocol)!=expected:raise ValueError('Frozen protocol changed')
        for name,h in plan['approval_sha256'].items():
            if digest(_input(name))!=h or read(ROOT/name).get('passed') is not True:raise ValueError('Passed snapshot approval changed')
        return resources(plan,prelaunch=prelaunch)
    before=guard(prelaunch=True);output=ROOT/RUN_DIRECTORY
    if any(p.exists() or p.is_symlink() for p in (output,PRIVATE)):raise ValueError('Fresh snapshot run paths required')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_CPU,(60,60));output.mkdir();create_journal(PRIVATE)
    started=time.monotonic();failure=None;assessment=None;old_hashes=False;errors=[];source=None
    manifest={'protocol_sha256':expected,'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'contract_sha256':plan['contract_sha256'],'resources_before':before,'new_ODE_LP_HTTP_target_calls':0}
    write_project(output/'manifest.json',manifest,plan)
    try:
        source=intake(plan);c=contracts();registry=read(ROOT/REGISTRY)
        compiled=compile_births((ROOT/SOURCE).read_text(),registry,c['columns'])
        literal=load(ROOT/MATH_HELPER,'snapshot_literal_math_only')
        rates,flags,errors=replay(compiled,source['names'],source['values'],source['conditions'],literal.calculate)
        selected=rates[:,:,c['selected_columns']]
        # Signed values and error flags survive every subsequent quality gate.
        for name,a in [('rates_mol_s.npy',rates),('flags.npy',flags),('selected_mol_s.npy',selected)]:
            save_private_array(PRIVATE,name,a,guard)
        private_write(PRIVATE,'metadata.json',body({'protocol_sha256':expected,'input_sha256':plan['input_sha256'],
            'contract_sha256':plan['contract_sha256'],'contract':c,'conditions':list(CONDITIONS),'times':list(TIMES),
            'source_inventory':source['source_inventory'],'arithmetic_errors':errors,
            'array_axes':['condition','stored_time','literal_birth_event'],'rate_unit':'mol/s',
            'arithmetic_helper_sha256':FIXED_PINS[MATH_HELPER]}),guard)
        assessment=assess(rates,flags,c['selected_columns'])
        verify_projection_hashes(selected,source['expected_old_eight_hashes']);old_hashes=True
        if not assessment['passed']:raise ValueError('Registered arithmetic/selected rate/input-domain gate failed')
    except Exception as error:failure=type(error).__name__+': '+str(error)
    after=None
    try:
        after=guard()
        if source is not None and source_inventory()!=source['source_inventory']:raise ValueError('Source journal changed after replay')
    except Exception as error:failure=(failure+'; ' if failure else '')+type(error).__name__+': '+str(error)
    summary={'schema':'expression_snapshot_result_v1','passed':failure is None,'protocol_sha256':expected,
        'failure':failure,'assessment':assessment,'accepted_eight_hashes_match':old_hashes,
        'source_protocol_sha256':FIXED_PINS[SOURCE_PLAN],'source_saved_review_sha256':FIXED_PINS[SOURCE_REVIEW],
        'contract_sha256':plan['contract_sha256'],'private_journal':{'path':str(PRIVATE),**private_inventory(PRIVATE)},
        'arithmetic_error_count':len(errors),'resources_before':before,'resources_after':after,
        'elapsed_seconds':time.monotonic()-started,'new_ODE_LP_HTTP_target_calls':0,
        'continuous_envelope_or_integrals_proved':False,'source_cell_isoform_assigned':False}
    write_project(output/'summary.json',summary,plan,failure_receipt=failure is not None)
    print(json.dumps({'passed':summary['passed'],'summary_sha256':digest(output/'summary.json')}))
    return int(not summary['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();raise SystemExit(run(args.run,args.sha256))
