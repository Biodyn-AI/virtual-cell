#!/usr/bin/env python3
"""Saved vertices and exact source comparison bounds; no model or optimizer."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
PHASE='continuous_resource_envelope_v1'
RESULT='results/continuous_resource_envelope_v1.json'
RESULT_CAP=65536
POLICY='results/resource_budget_phase_v55.json'
SOURCE_PLAN='models/source_birth_bounds_v2.json'
SOURCE_RESULT='results/source_birth_bounds_v2.json'
SOURCE_REVIEW='results/source_birth_bounds_saved_review_v2.json'
SOURCE_CLOSURE='results/source_birth_bounds_preservation_v2.json'
RESOURCE_PLAN='models/cytoplasmic_resources_v4.json'
RESOURCE_SUMMARY='runs/cytoplasmic_resources_v4/summary.json'
RESOURCE_REVIEW='results/cytoplasmic_resources_saved_review_v4.json'
RESOURCE_CLOSURE='results/cytoplasmic_resources_preservation_v4.json'
OLD2_SUMMARY='runs/cytoplasmic_resources_v2/summary.json'
OLD3_SUMMARY='runs/cytoplasmic_resources_v3/summary.json'
OLD57='results/cytoplasmic_resources_partial_review_v2.json'
JOURNALS={label:Path('/home/ubuntu/.cache/vhcell-cytoplasmic-resources-'+version)
    for label,version in [('V2','v2'),('V3','v3'),('V4','v4')]}
CONTEXTS=('Human2_Ham_QC','MCF10A_REGP')
SHAPES={CONTEXTS[0]:[8536,13072],CONTEXTS[1]:[4961,6986]}
OLD_SHAPES={CONTEXTS[0]:[8454,12908],CONTEXTS[1]:[4879,6822]}
APPROVALS=('results/continuous_resource_envelope_root_review_v1.json','results/continuous_resource_envelope_prelaunch_review_v1.json')
LIMITS={'CPU_seconds':600,'whole_wall_seconds':660,'RSS_bytes':1073741824,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
CONVERSION=36_000_000_000_000_000
FIXED_PINS={
    POLICY:'4e4e3cadfaed7ef6e1173b7fb323a69d1a608d88dd6551ad7be583262305c8f6',
    SOURCE_PLAN:'f9d3f6430cb9d7a02966d1118ded88342e8dd38cd1aa94d57548bc0c064e5e86',
    SOURCE_RESULT:'9e9a607c68e603842fded721e3d6c2d0e9c503eba57191a9c7ddf03a8b29e25b',
    SOURCE_REVIEW:'9debff6ef160a6e6c1f47c3944f0424d9bdc600fb91a09966964d87616d0335e',
    SOURCE_CLOSURE:'9acd04e162a01f1b179131bfd610a7cf589399494813cbd49b0536df5386dc0f',
    RESOURCE_PLAN:'f4704aff5b433a0e94b37f9537fed299215f40e49a08d9d476ab8c3b2020b8f5',
    RESOURCE_SUMMARY:'8006d707af06a0774c83d6756eec9d68560d3e025bef6d806b8ec4791c0ede60',
    RESOURCE_REVIEW:'dbe0fc74ab0dd85919ebe0c366b700c6a1e1442483c8dca9fa8e2f7c62739048',
    RESOURCE_CLOSURE:'be76f23f754b7dd182bdb59fd1599c3064998cb328abb44496813c0a16f8f3fe',
    OLD2_SUMMARY:'d3576f006d2ff469e0347a6c2d0759afe4042d25ec32f49f5a80c4f88b3ed866',
    OLD3_SUMMARY:'6528ee7d6ff0a6b38081ef3688cc9a9d2be52fb7770ccdf10d43603b8e770c87',
    OLD57:'b267c2f6f6ccdfe12a145415269f20057f235cff48bc0018abfd713182ea5d72'}
MATH_FILES=('src/vhcell/convex_envelope.py','tests/test_convex_envelope.py','docs/CONVEX_ENVELOPE_MATH.md')
AUTHOR_FILES=('scripts/audit_continuous_resources_v1.py','tests/test_continuous_resources_v1.py','docs/CONTINUOUS_RESOURCES_V1_PLAN.md')
ROOT_PRODUCER='code_history/review_continuous_resources_root_v1.py'
SAVED_PRODUCER='code_history/review_continuous_resources_saved_v1.py'
PHASE_FILES=(*MATH_FILES,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,
    'results/continuous_resource_envelope_saved_review_v1.json','models/continuous_resource_envelope_draft_v1.json',
    'models/continuous_resource_envelope_v1.json',*APPROVALS,RESULT,
    'docs/CONTINUOUS_RESOURCES_V1_RESULT.md','results/continuous_resource_envelope_preservation_v1.json')
INPUTS=(*FIXED_PINS,*MATH_FILES,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER)


def read(path):return json.loads(Path(path).read_text())
def encoded(value):return (json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
def contract_digest(value):return hashlib.sha256((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()).hexdigest()


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(65536),b''):checksum.update(block)
    return checksum.hexdigest()


def profile_contract():
    """No real bounds, vertices, operators or contracts are activated here."""
    return {'schema':PHASE,'maximum_code_bytes':262144,'result_path':RESULT,'maximum_result_bytes':RESULT_CAP,
        'limits':dict(LIMITS),'conditions':['EGF_1nM','EGF_1nM_tight'],'owners':162,'contexts':list(CONTEXTS),
        'private_input_files':1124,'vertices_per_context':163,'interpreted_vector_NPYs':326,
        'old_vectors_RAM_lifted_including_baselines':162,'new_private_bytes':0,
        'conversion_integer_mol_s_to_mmol_gDW_h':CONVERSION,'no_additional_RNA_length_factor':True,
        'certificate_scope':'Uniform ideal-real convex-hull numerical residual/bound tolerances, conditional source binary-real bounds and EIF4E>=0; not exact biochemical or rounded-machine enclosure.',
        'failure_scope':'Failure of this sufficient simplex certificate does not prove infeasibility.',
        'old_REGP57_original_JSON_status_objective_available':False}


def require_plan(plan,frozen=True):
    if (any(plan.get(k)!=v for k,v in profile_contract().items())or plan.get('status')not in ('DRAFT','FROZEN')
            or set(plan.get('input_sha256',{}))!=set(INPUTS)or plan.get('phase_files')!=list(PHASE_FILES)
            or not re.fullmatch('[0-9a-f]{64}',str(plan.get('metadata_contract_sha256','')))):
        raise ValueError('Exact lazy envelope profile/input/16-file contract required')
    if frozen and (plan['status']!='FROZEN'or set(plan.get('approval_sha256',{}))!=set(APPROVALS)):
        raise ValueError('Frozen root and peer approvals required')


def verify_map(mapping):
    for name,sha in mapping.items():
        path=ROOT/name
        if (Path(name).is_absolute()or'..'in Path(name).parts or path.is_symlink()or not path.is_file()
                or not path.resolve().is_relative_to(ROOT)or digest(path)!=sha):raise ValueError('Public pinned input changed: '+name)


def closure_entries(entries):
    """The two sealed parents use a path map and row list respectively."""
    if isinstance(entries,dict):
        rows=[(name,record.get('bytes'),record.get('sha256'))for name,record in entries.items()if isinstance(record,dict)]
        if len(rows)!=len(entries):raise ValueError('Literal closure entry records required')
    elif isinstance(entries,list):
        if any(not isinstance(row,list)or len(row)!=3 for row in entries):raise ValueError('Literal closure triples required')
        rows=[tuple(row)for row in entries]
    else:raise ValueError('Accepted closure entry format required')
    if not rows or any(not isinstance(name,str)or type(size)is not int or size<0
            or not isinstance(sha,str)or not re.fullmatch('[0-9a-f]{64}',sha)for name,size,sha in rows):
        raise ValueError('Nonempty literal closure paths, sizes and hashes required')
    return rows


def authenticate(plan):
    """Closed public provenance only; no private path is touched."""
    if any(plan['input_sha256'].get(n)!=h for n,h in FIXED_PINS.items()):raise ValueError('Required parent/policy pin changed')
    verify_map(plan['input_sha256']);verify_map(FIXED_PINS)
    for parent_name in (SOURCE_PLAN,RESOURCE_PLAN):
        parent=read(ROOT/parent_name)
        if parent.get('status')!='FROZEN':raise ValueError('Frozen accepted parent required')
        verify_map(parent['input_sha256']);verify_map(parent['approval_sha256'])
    # Authenticate each accepted closure's actual artifact entries, without
    # treating archived DRAFT input maps as current executable requirements.
    for closure_name in (SOURCE_CLOSURE,RESOURCE_CLOSURE):
        closure=read(ROOT/closure_name)
        if closure.get('preservation_passed')is not True or closure.get('independent_replay_passed')is not True:
            raise ValueError('Independently accepted closed parent required')
        for name,size,sha in closure_entries(closure['entries']):
            verify_map({name:sha})
            if (ROOT/name).stat().st_size!=size:raise ValueError('Closed artifact size changed')
    source=read(ROOT/SOURCE_RESULT);sr=read(ROOT/SOURCE_REVIEW)
    metabolic=read(ROOT/RESOURCE_SUMMARY);mr=read(ROOT/RESOURCE_REVIEW)
    if (source.get('passed')is not True or sr.get('passed')is not True or metabolic.get('passed')is not True or mr.get('passed')is not True
            or source['protocol_sha256']!=FIXED_PINS[SOURCE_PLAN]or sr['result_sha256']!=FIXED_PINS[SOURCE_RESULT]
            or sr['protocol_sha256']!=FIXED_PINS[SOURCE_PLAN]or mr['protocol_sha256']!=FIXED_PINS[RESOURCE_PLAN]
            or metabolic['protocol_sha256']!=FIXED_PINS[RESOURCE_PLAN]or mr['summary_sha256']!=FIXED_PINS[RESOURCE_SUMMARY]
            or mr.get('all_evidence_unchanged_before_after')is not True or mr['independently_checked_vectors']!=648
            or mr['old_private_files']!=550 or mr['new_private']['files']!=574
            or source.get('original_six_case_initializers_certified')is not False
            or source.get('native_rounded_RHS_or_solver_enclosure_claimed')is not False):
        raise ValueError('Accepted source comparison and immutable complete162 basis required')
    for name,sha in plan.get('approval_sha256',{}).items():
        verify_map({name:sha})
        if read(ROOT/name).get('passed')is not True:raise ValueError('Passed envelope approval required')


def context_spec(context):
    if context not in CONTEXTS:raise ValueError('Registered metabolic context required')
    peaks=[]
    for axis in range(162):
        journal='V4'if axis>=80 else 'V3'if context==CONTEXTS[1]and axis>=58 else'V2'
        peaks.append({'axis':axis,'journal':journal,'file':f'endpoints/{context}_{axis}_peak.npy'})
    return {'expected_shape':SHAPES[context],'old_shape':OLD_SHAPES[context],
        'operator':{'journal':'V4','matrix':f'operators/{context}_csr.npz','bounds':f'operators/{context}_bounds.npy','metadata':f'operators/{context}.json'},
        'old_operator_metadata':{'journal':'V2','file':f'operators/{context}.json'},
        'baseline':{'journal':'V2','file':f'endpoints/{context}_0_zero.npy'},'peaks':peaks,
        'capacity_source':{'public_file':RESOURCE_SUMMARY,'keys':['contexts',context,'capacities']},
        'recovered57_without_original_JSON':context==CONTEXTS[1]}


def contracts():
    """Root-gated public order/inventory metadata; no Q/capacity instantiation."""
    verify_map(FIXED_PINS)
    source_plan=read(ROOT/SOURCE_PLAN);source=read(ROOT/SOURCE_RESULT);resource_summary=read(ROOT/RESOURCE_SUMMARY)
    events=source['bounds']['event_order'];columns=resource_summary['references_columns']
    reference_events=[row[columns.index('event')]for row in resource_summary['references_rows']]
    if (len(events)!=len(set(events))or len(events)!=162 or events!=reference_events
            or source_plan['conditions']!=['EGF_1nM','EGF_1nM_tight']
            or source['reference_metadata_sha256']!=resource_summary['metadata_contract_sha256']):
        raise ValueError('Same exact162 conditional reference/event order required')
    journals={}
    for label,name,count in [('V2',OLD2_SUMMARY,475),('V3',OLD3_SUMMARY,75),('V4',RESOURCE_SUMMARY,574)]:
        record=read(ROOT/name)['private_journal'];files=record['inventory']
        if record['path']!=str(JOURNALS[label])or len(files)!=count:raise ValueError('Exact accepted journal namespace/count')
        journals[label]={'path':record['path'],'files':files,'inventory_sha256':contract_digest(files)}
    for context in CONTEXTS:
        spec=context_spec(context)
        for item in (spec['baseline'],spec['old_operator_metadata'],*spec['peaks']):
            if item['file']not in journals[item['journal']]['files']:raise ValueError('Every fixed saved route must exist in the sealed inventory')
        if context==CONTEXTS[1]and'endpoints/'+context+'_57.json'in journals['V2']['files']:
            raise ValueError('Recovered57 cannot acquire a fabricated original endpoint JSON')
    return {'schema':'continuous_resource_metadata_v1','event_order':events,'conditions':source_plan['conditions'],
        'journals':journals,'contexts':{c:context_spec(c)for c in CONTEXTS},
        'source_result_sha256':FIXED_PINS[SOURCE_RESULT],'accepted_resource_review_sha256':FIXED_PINS[RESOURCE_REVIEW],
        'source_bound_columns':source['bounds']['columns'],'Q_instantiated':False,'operator_or_vertices_read':False}


def authenticate_journal(prefix,expected):
    prefix=Path(prefix);s=prefix.lstat()
    if prefix.is_symlink()or prefix.resolve()!=prefix or not stat.S_ISDIR(s.st_mode)or stat.S_IMODE(s.st_mode)!=0o700 or s.st_uid!=os.getuid():
        raise ValueError('Canonical retained owned0700 journal required')
    directories={Path('.')}
    for name in expected:
        p=Path(name)
        if p.is_absolute()or'..'in p.parts:raise ValueError('Safe declared journal member required')
        directories.update(p.parents)
    observed={};seen_dirs={Path('.')}
    for p in prefix.rglob('*'):
        st=p.lstat();relative=p.relative_to(prefix)
        if p.is_symlink()or st.st_uid!=os.getuid():raise ValueError('Retained journal ownership/link changed')
        if stat.S_ISDIR(st.st_mode):
            if relative not in directories or stat.S_IMODE(st.st_mode)!=0o700:raise ValueError('Unexpected retained directory')
            seen_dirs.add(relative);continue
        if (not stat.S_ISREG(st.st_mode)or relative.as_posix()not in expected or st.st_nlink!=1 or stat.S_IMODE(st.st_mode)!=0o600):
            raise ValueError('Retained regular single-link0600 file required')
        observed[relative.as_posix()]={'bytes':st.st_size,'allocated_bytes':st.st_blocks*512,'sha256':digest(p)}
    if observed!=expected or seen_dirs!=directories:raise ValueError('Whole retained journal bytes/modes/names changed')
    return observed


def authenticate_journals(metadata):
    return {name:contract_digest(authenticate_journal(record['path'],record['files']))for name,record in metadata['journals'].items()}


def exact_requests(bounds,event_order):
    if bounds['event_order']!=event_order or len(event_order)!=162 or len(bounds['rows'])!=81:raise ValueError('Exact81/162 rational source bound order')
    columns=bounds['columns'];Q=[]
    for i,row in enumerate(bounds['rows']):
        gene=row[columns.index('gene')]
        if event_order[2*i:2*i+2]!=[gene+'_RNA',gene+'_protein']:raise ValueError('RNA/protein pairing changed')
        for key in ('TC','TL'):
            text=row[columns.index(key)]
            if not isinstance(text,str):raise ValueError('Canonical exact Fraction strings required')
            value=Fraction(text)
            if str(value)!=text or value<0:raise ValueError('Nonnegative canonical rational bound required')
            Q.append(value*CONVERSION)
    return tuple(Q)


def operator_hashes(matrix,bounds,metadata):
    return {'reaction_order_sha256':hashlib.sha256(encoded(metadata['reaction_ids'])).hexdigest(),
        'metabolite_order_sha256':hashlib.sha256(encoded(metadata['metabolite_ids'])).hexdigest(),
        'bounds_sha256':hashlib.sha256(bounds.astype('<f8').tobytes()).hexdigest(),
        'CSR_sha256':hashlib.sha256(matrix.data.astype('<f8').tobytes()+matrix.indices.astype('<u4').tobytes()+matrix.indptr.astype('<u4').tobytes()).hexdigest(),
        'audits_sha256':hashlib.sha256(encoded(metadata['audits'])).hexdigest()}


def read_operator_files(paths):
    from scipy.sparse import csr_matrix
    metadata=read(paths['metadata']);shape=tuple(metadata['shape'])
    with np.load(paths['matrix'],allow_pickle=False)as a:
        if set(a.files)!={'data','indices','indptr','shape'}or a['shape'].tolist()!=list(shape):raise ValueError('Literal saved CSR fields/shape required')
        data,indices,pointer=a['data'],a['indices'],a['indptr']
        if (data.dtype!=np.dtype('<f8')or data.ndim!=1 or indices.dtype.kind not in 'iu'or indices.shape!=data.shape
                or pointer.dtype.kind not in 'iu'or pointer.shape!=(shape[0]+1,)or pointer[0]!=0
                or pointer[-1]!=len(data)or not np.isfinite(data).all()):raise ValueError('Finite literal canonical CSR storage required')
        for row in range(shape[0]):
            start,end=int(pointer[row]),int(pointer[row+1]);cols=indices[start:end]
            if not 0<=start<=end<=len(data)or np.any(cols>=shape[1])or np.any(cols<0)or np.any(cols[1:]<=cols[:-1]):
                raise ValueError('No duplicate, unsorted, out-of-range or malformed CSR storage')
        matrix=csr_matrix((data,indices,pointer),shape=shape)
    bounds=np.load(paths['bounds'],allow_pickle=False)
    if (bounds.dtype!=np.dtype('<f8')or bounds.shape!=(shape[1],2)or not np.isfinite(bounds).all()or np.any(bounds[:,0]>bounds[:,1])
            or len(metadata['reaction_ids'])!=shape[1]
            or len(metadata['metabolite_ids'])!=shape[0]):raise ValueError('Saved bounds/ID dimensions changed')
    if len(set(metadata['reaction_ids']))!=shape[1]or len(set(metadata['metabolite_ids']))!=shape[0]or operator_hashes(matrix,bounds,metadata)!=metadata['hashes']:
        raise ValueError('Saved complete operator hashes/order changed')
    return {'matrix':matrix,'bounds':bounds,'metadata':metadata}


def embedding_columns(old,new):
    record=new['embedding'];columns=record['column_indices'];rows=record['row_indices']
    if (record['old_shape']!=old['shape']or record['new_shape']!=new['shape']or len(columns)!=old['shape'][1]
            or len(set(columns))!=len(columns)or len(rows)!=old['shape'][0]or len(set(rows))!=len(rows)
            or any(type(x)is not int or not 0<=x<new['shape'][1]for x in columns)
            or any(type(x)is not int or not 0<=x<new['shape'][0]for x in rows)
            or [new['reaction_ids'][i]for i in columns]!=old['reaction_ids']
            or [new['metabolite_ids'][i]for i in rows]!=old['metabolite_ids']
            or record['new_column_indices']!=[i for i in range(new['shape'][1])if i not in set(columns)]):
        raise ValueError('Exact accepted old/new ID embedding map required')
    return columns


def lift(value,columns,width):
    if value.dtype!=np.dtype('<f8')or value.shape!=(len(columns),)or not np.isfinite(value).all():raise ValueError('Finite old vertex in exact source order required')
    out=np.zeros(width,dtype='<f8');out[columns]=value
    if out[columns].tobytes()!=value.tobytes():raise ValueError('Old vertex bits changed in RAM lift')
    return out


def read_capacities(summary,context,owners=162):
    values=summary['contexts'][context]['capacities']
    if (len(values)!=owners or any(type(x)not in (int,float)or not math.isfinite(x)or x<=1e-7 for x in values)):
        raise ValueError('Independently attested resolved positive achieved capacities required')
    return np.asarray(values,dtype='<f8')


def load_context(metadata,context):
    spec=metadata['contexts'][context]
    paths={key:JOURNALS[spec['operator']['journal']]/spec['operator'][key]for key in ('matrix','bounds','metadata')}
    operator=read_operator_files(paths);meta=operator['metadata']
    old=read(JOURNALS['V2']/spec['old_operator_metadata']['file'])
    if meta['shape']!=spec['expected_shape']or old['shape']!=spec['old_shape']or len(meta['audits'])!=162:
        raise ValueError('Accepted common162 operator dimension/order required')
    mapping=embedding_columns(old,meta);width=meta['shape'][1]
    baseline=lift(np.load(JOURNALS['V2']/spec['baseline']['file'],allow_pickle=False),mapping,width)
    peaks=[]
    for route in spec['peaks']:
        value=np.load(JOURNALS[route['journal']]/route['file'],allow_pickle=False)
        if route['axis']<80:value=lift(value,mapping,width)
        if value.dtype!=np.dtype('<f8')or value.shape!=(width,)or not np.isfinite(value).all():raise ValueError('Finite complete saved peak required')
        peaks.append(value)
    tasks=[];ports=[];ids=meta['reaction_ids']
    for event,audit in zip(metadata['event_order'],meta['audits']):
        if audit['event']!=event:raise ValueError('Native task owner order changed')
        tasks.append(ids.index(audit['translation_reaction']));ports.append(ids.index(audit['delivery_reaction']))
    capacities=read_capacities(read(ROOT/RESOURCE_SUMMARY),context)
    if context==CONTEXTS[1]:
        recovered=read(ROOT/OLD57)['unacknowledged_axis57']
        if (recovered.get('eligible')is not True or recovered['axis']!=57 or recovered['context']!=context
                or recovered['capacity_from_peak_task_flux']!=float(capacities[57])
                or recovered['original_endpoint_JSON_absent']is not True or recovered['original_LP_status_available']is not False
                or recovered['original_objective_scale_available']is not False or recovered['optimality_claimed']is not False
                or recovered['task_reaction']!=ids[tasks[57]]or recovered['delivery_reaction']!=ids[ports[57]]):
            raise ValueError('Recovered57 achieved-capacity provenance changed')
    return {**operator,'baseline':baseline,'peaks':np.asarray(peaks,dtype='<f8'),'capacities':capacities,'tasks':tasks,'ports':ports}


def assess_contexts(packs,Q,certifier):
    reports={c:{'certificate':certifier(packs[c]['matrix'],packs[c]['bounds'],packs[c]['baseline'],packs[c]['peaks'],
        packs[c]['capacities'],Q,packs[c]['tasks'],packs[c]['ports'],expected_axes=162)}for c in CONTEXTS}
    return {'passed':all(r['certificate']['passed']for r in reports.values()),'contexts':reports,'infeasibility_proved':False}


def read_saved_inputs(metadata):
    from vhcell.convex_envelope import certify_envelope
    source=read(ROOT/SOURCE_RESULT);Q=exact_requests(source['bounds'],metadata['event_order'])
    packs={context:load_context(metadata,context)for context in CONTEXTS}
    report=assess_contexts(packs,Q,certify_envelope)
    return {**report,
        'event_order':metadata['event_order'],'Q_mmol_gDW_h':[str(q)for q in Q],'Q_exact_string_sha256':contract_digest([str(q)for q in Q]),
        'common_operator_hashes':{c:packs[c]['metadata']['hashes']for c in CONTEXTS},'interpreted_vectors':326,'old_vectors_lifted_RAM_only':162,
        'original_REGP57_JSON_status_objective_available':False,'no_additional_RNA_length_factor':True,
        'scope':'Conditional source ideal-real bounds and uniform convex-hull numerical tolerance certificate. Failure is not infeasibility; no native floating-path or physical coupling claim.'}


def intake(plan):
    metadata=contracts()
    if contract_digest(metadata)!=plan['metadata_contract_sha256']:raise ValueError('Frozen saved-input metadata changed')
    before=authenticate_journals(metadata)
    try:result=read_saved_inputs(metadata)
    except Exception as error:
        try:authenticate_journals(metadata)
        except Exception as after:raise ValueError(str(error)+'; final retained journal authentication: '+str(after))from error
        raise
    after=authenticate_journals(metadata)
    if before!=after:raise ValueError('Retained1124 inventory changed during audit')
    return {**result,'all1124_private_files_unchanged_before_after':True,
        'private_journals':{k:{'path':v['path'],'files':len(v['files']),'inventory_sha256':after[k]}for k,v in metadata['journals'].items()}}


def resources(plan,extra=0,prelaunch=False):
    code=sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())+extra
    project=sum(p.stat().st_size for p in ROOT.rglob('*')if p.is_file())+extra;free=shutil.disk_usage(ROOT).free-extra
    policy=read(ROOT/POLICY);cap=policy['open_phases'][PHASE]['maximum_complete_project_bytes']
    future=cap-code+sum(v['remaining_bytes']for n,v in policy['open_phases'].items()if n!=PHASE)+policy['reserved_future_output_bytes']
    private=sum(policy.get('new_private_caches',{}).values())
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()if line.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF);rss=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    peak=usage.ru_maxrss*1024
    if (code>cap or project+future>=policy['maximum_project_path_visible_bytes']or free-future-private<policy['minimum_filesystem_free_bytes']
            or memory<(LIMITS['prelaunch_MemAvailable_bytes']if prelaunch else LIMITS['live_MemAvailable_bytes'])
            or max(rss,peak)>LIMITS['RSS_bytes']or usage.ru_utime+usage.ru_stime>LIMITS['CPU_seconds']):raise ValueError('Complete audit/global reserve/CPU/RSS/free/memory limit')
    return {'complete_phase_bytes_plus_pending':code,'project_bytes_plus_pending':project,'free_bytes_after_pending':free,
        'remaining_project_bytes':future,'reserved_private_bytes':private,'MemAvailable_bytes':memory,'RSS_bytes':rss,
        'peak_RSS_bytes':peak,'CPU_seconds':usage.ru_utime+usage.ru_stime}


def run(protocol,expected):
    plan=read(protocol);require_plan(plan);authenticate(plan)
    if digest(protocol)!=expected:raise ValueError('Frozen saved-envelope protocol changed')
    output=ROOT/RESULT
    if output.exists()or output.is_symlink():raise FileExistsError('One fresh saved audit only')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(600,600))
    before=resources(plan,prelaunch=True);started=time.monotonic()
    result={'schema':'continuous_resource_envelope_result_v1','passed':False,'failure':None,'protocol_sha256':expected,
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'conditions':plan['conditions'],'resources_before':before,'native_RHS_rate_ODE_LP_HTTP_constructor_calls':0,'new_private_bytes':0}
    try:
        result.update(intake(plan));authenticate(plan)
        if digest(protocol)!=expected:raise ValueError('Protocol changed after saved audit')
        result['all_public_pins_unchanged_after']=True;result['elapsed_seconds']=time.monotonic()-started
        result['resources_after']=resources(plan,extra=len(encoded(result)))
    except Exception as error:result.update(passed=False,failure={'type':type(error).__name__,'message':str(error)})
    payload=encoded(result)
    if len(payload)>RESULT_CAP:
        result={k:result[k]for k in ('schema','protocol_sha256','metadata_contract_sha256','input_sha256','approval_sha256')}
        result.update(passed=False,failure={'type':'ResultCapError','message':'Candidate exceeded fixed result cap; retained sources unchanged.'},
            unretained_candidate_bytes=len(payload),unretained_candidate_sha256=hashlib.sha256(payload).hexdigest());payload=encoded(result)
    spent=sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())
    if len(payload)>RESULT_CAP or spent+len(payload)>plan['maximum_code_bytes']:raise ValueError('Hard result/whole-phase cap')
    with os.fdopen(os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb')as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'passed':result['passed'],'result_sha256':digest(output),'bytes':len(payload)}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();raise SystemExit(run(args.run,args.sha256))
