#!/usr/bin/env python3
"""Two operator gates, then only new reference axes; parent stays model-free."""
import argparse
from functools import lru_cache
import gc
import hashlib
import importlib.util
import io
import json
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
PHASE='cytoplasmic_resources_v4'
RUN_DIRECTORY='runs/'+PHASE
PRIVATE=Path('/home/ubuntu/.cache/vhcell-cytoplasmic-resources-v4')
JOURNAL_CAP=67108864
GROUP_CAPS={'endpoints':33554432,'operators':16777216,'batches':4194304,'proofs':1048576,'demands':2097152}
CONTEXTS=['Human2_Ham_QC','MCF10A_REGP']
SHAPES={'Human2_Ham_QC':[8536,13072],'MCF10A_REGP':[4961,6986]}
LIMITS={'CPU_seconds':3000,'child_wall_seconds':3300,'whole_wall_seconds':3330,'RSS_bytes':4294967296,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
BATCH_LIMITS={'CPU_seconds':300,'wall_seconds':360,'kill_grace_seconds':5,'log_bytes':16384,'receipt_bytes':16384}
OPERATOR_LIMITS={'CPU_seconds':120,'wall_seconds':150,'kill_grace_seconds':5,'log_bytes':16384,'receipt_bytes':32768}
APPROVALS=('results/cytoplasmic_resources_root_review_v4.json','results/cytoplasmic_resources_prelaunch_review_v4.json')
POLICY='results/resource_budget_phase_v50.json'
OLD_WORKER='scripts/run_cytoplasmic_resources_v3.py'
OLD_PLAN='models/cytoplasmic_resources_v3.json'
OLD_SUMMARY='runs/cytoplasmic_resources_v3/summary.json'
OLD_REVIEW='results/cytoplasmic_resources_saved_review_v3.json'
OLD_CLOSURE='results/cytoplasmic_resources_preservation_v3.json'
ENCODING_PLAN='models/shared_stock_encoding_v2.json'
ENCODING_SUMMARY='runs/shared_stock_encoding_v2/summary.json'
ENCODING_REVIEW='results/shared_stock_encoding_saved_review_v2.json'
ENCODING_CLOSURE='results/shared_stock_encoding_preservation_v2.json'
ALL_BIRTHS='results/all_birth_invariants_v1.json'
ZERO_PROOF='results/source_invariant_registry_v1.json'
REGISTRY='results/expression_birth_registry_v1.json'
OLD80_DATA_SHA='7b8b68e7d7dd38a4bd350ccb88ecf87b07bcfbf1126f4e639e472b29fa498900'
FIXED_PINS={
    POLICY:'168f06e578cac57a8a87eb78a283a82957e32c0215f0a870ed4b13246ac26156',
    OLD_WORKER:'c1e3519621ec4343afa42ea3119ad32a89e663e4abc7122980d202c8beaec560',
    OLD_PLAN:'89e966286d7ce2b0996e6b47819856e062533b0ca6aa8788a32cad61bb0e5f21',
    OLD_SUMMARY:'6528ee7d6ff0a6b38081ef3688cc9a9d2be52fb7770ccdf10d43603b8e770c87',
    OLD_REVIEW:'045e00a365c33b0c332c72952b608c6b0b4b2bd58ea4b8f24e448c5e1efd222e',
    OLD_CLOSURE:'d2fb819bb5c5604b14a4b2374f03fc196da6961ce1582b4c4fd82b4e61fd07b5',
    ENCODING_PLAN:'56e2bf956145c328b93619e6e9d324f23887102c56199e02fa30248b02a67d6a',
    ENCODING_SUMMARY:'7c476b69e2f759b7d2a00fc2e5f952aa7a0dad00a58a266de9daf22bd59fda20',
    'runs/shared_stock_encoding_v2_exit.json':'850bd8e63f78eb936d923c4c9e5ee8a66069d5b5bc6b7b66c443f6c3b58491b8',
    ENCODING_REVIEW:'c9a9b68d2567922e79730c68f2ed679ee0b84c0dab90ee806accf052f8869123',
    ENCODING_CLOSURE:'93edb808a66e28587c39a5ae5ff5cea0039efa01f57c021d036758baa6dd6738',
    ALL_BIRTHS:'d9992422f2855849fc28d9f9e49c3da57b5ee80d1df8791375de52ec9fe56a89',
    ZERO_PROOF:'8400f1c4f5a5bb6c2ff5d5156c0a5311f7d6c482e264269e26404398b2886327',
    REGISTRY:'43f896582f635ab14984197958e3eb37720c135dd159210f98489181c0af36f4',
    'src/vhcell/task_assembly_v3.py':'523cc36db0a88aeb3a64c3e8c5be83509e3938c73914915f805f7413fda0968a',
    'src/vhcell/operator_embedding.py':'6dd5b292bb253f3d87ee8cf9bdda7e976495ee897ec9993d81760c6f0949d981',
}


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


@lru_cache(maxsize=1)
def previous():
    if digest(ROOT/OLD_WORKER)!=FIXED_PINS[OLD_WORKER]:raise ValueError('Immutable eighty-owner worker changed')
    return load(ROOT/OLD_WORKER,'accepted_eighty_resource_source')


def base():
    # V3 -> V2 batching -> V1 metadata/unchanged eight-owner math wrapper.
    return previous().previous().previous()


INPUTS=tuple(dict.fromkeys((*previous().INPUTS,*FIXED_PINS,
    'tests/test_task_assembly_v3.py','tests/test_operator_embedding.py',
    'scripts/run_cytoplasmic_resources_v4.py','tests/test_cytoplasmic_resources_v4.py','docs/CYTOPLASMIC_RESOURCES_V4_PLAN.md',
    'scripts/launch_cytoplasmic_resources_v4.py','tests/test_cytoplasmic_resources_launcher_v4.py',
    'code_history/review_cytoplasmic_resources_root_v4.py')))


def encoded(value):return previous().encoded(value)


def contract_digest(value):
    return hashlib.sha256((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()).hexdigest()


def array_digest(value):return hashlib.sha256(np.asarray(value).tobytes(order='C')).hexdigest()


def batches():
    return [{'context':c,'offset':start,'axes':list(range(start,min(start+8,162)))} for c in CONTEXTS for start in range(80,162,8)]


def validate_batch(context,offset):
    if context not in CONTEXTS or type(offset)is not int or offset not in range(80,162,8):
        raise ValueError('One fixed new82-owner batch required')
    return list(range(offset,min(offset+8,162)))


def profile_contract():
    """Constants only: no accepted-reference/private/model activation."""
    return {'schema':PHASE,'run_directory':RUN_DIRECTORY,'limits':dict(LIMITS),
        'private_journal':{'path':str(PRIVATE),'maximum_bytes':JOURNAL_CAP},'maximum_code_bytes':1048576,
        'project_output_caps':{'manifest.json':32768,'summary.json':262144},'contexts':list(CONTEXTS),
        'common_operator_shapes':dict(SHAPES),'fixed_batches':batches(),'batch_limits':dict(BATCH_LIMITS),
        'operator_limits':dict(OPERATOR_LIMITS),'operator_gates_before_any_LP':list(CONTEXTS),
        'old_eighty_source_profile_sha256':FIXED_PINS[OLD_PLAN],
        'shared41_encoding_summary_sha256':FIXED_PINS[ENCODING_SUMMARY],
        'all278_invariant_view_sha256':FIXED_PINS[ALL_BIRTHS],'old80_data_sha256':OLD80_DATA_SHA,
        'owners':162,'new_owners_per_context':82,'old_endpoint_vectors_lifted_RAM_only':320,
        'new_endpoint_vectors':328,'witnesses_per_context':224,'dry_mass_pg':100,
        'objective_scale':{'RNA':'reference_length','protein':1,'compute_upper_bound':False},
        'quality':'Unchanged primal1e-9; closed other161 tasks/drains literalzero; request-relative1e-10,incremental1e-6; achieved endpoints not exact optima.',
        'journal_contract':{'group_caps':dict(GROUP_CAPS),'maximum_files':574,'operator_files':6,
            'operator_receipts_logs':6,'batch_receipts_logs':66,'endpoint_files':492,'demand_files':4,
            'old_operator_or_vector_copies':0},
        'scope':'Conditional reference-body sampled inner feasibility only; no gene-resolved functional stock join, cell isoform, feedback, continuous envelope or new rates/ODE/HTTP.'}


def require_plan(plan,frozen=True):
    if (any(plan.get(k)!=v for k,v in profile_contract().items()) or set(plan.get('input_sha256',{}))!=set(INPUTS)
            or plan.get('status')not in ('DRAFT','FROZEN')
            or not re.fullmatch('[0-9a-f]{64}',str(plan.get('metadata_contract_sha256','')))
            or not isinstance(plan.get('phase_files'),list) or len(plan['phase_files'])!=len(set(plan['phase_files']))
            or any(Path(n).is_absolute() or '..' in Path(n).parts for n in plan['phase_files'])
            or not {RUN_DIRECTORY+'/manifest.json',RUN_DIRECTORY+'/summary.json'}<=set(plan['phase_files'])):
        raise ValueError('Exact lazy162-owner contract and complete phase inventory required')
    if frozen and (plan['status']!='FROZEN' or set(plan.get('approval_sha256',{}))!=set(APPROVALS)):
        raise ValueError('Frozen root and peer approvals required')


def verify_map(mapping):
    for name,checksum in mapping.items():
        path=ROOT/name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT) or digest(path)!=checksum:
            raise ValueError('Pinned project input changed: '+name)


def authenticate(plan):
    if any(plan['input_sha256'].get(n)!=h for n,h in FIXED_PINS.items()):raise ValueError('Fixed162 source pin changed')
    verify_map(plan['input_sha256']);previous().authenticate(read(ROOT/OLD_PLAN))
    for name in (ENCODING_PLAN,):
        closed=read(ROOT/name);verify_map(closed['input_sha256']);verify_map(closed['approval_sha256'])
    for name in (OLD_CLOSURE,ENCODING_CLOSURE):
        closed=read(ROOT/name)
        if closed.get('preservation_passed')is not True:raise ValueError('Accepted closed inputs required')
        for entry in closed['entries']:
            n,size,h=entry
            if (ROOT/n).stat().st_size!=size or digest(ROOT/n)!=h:raise ValueError('Closed accepted evidence changed')
    if any(read(ROOT/n).get('passed')is not True for n in (OLD_SUMMARY,OLD_REVIEW,ENCODING_SUMMARY,ENCODING_REVIEW,ALL_BIRTHS)):
        raise ValueError('Accepted eighty-owner,41coding andall-birth seals required')


def expected_events(registry):
    result=[];legend=registry['compartments']
    for kind,prefix in [('RNA','vTC'),('protein','vTL')]:
        for index,values in enumerate(registry['rows'],1):
            row=dict(zip(registry['columns'],values));gene=row['gene']
            if kind=='protein' and row['protein']is None:continue
            result.append({'name':gene+'_'+kind,'reaction':prefix+str(index),'gene':gene,
                'product':'m_'+gene if kind=='RNA' else row['protein'],
                'extent_compartment':legend[row['TC_extent_compartment' if kind=='RNA' else 'TL_extent_compartment']]['id'],
                'product_compartment':legend[row['rna_compartment' if kind=='RNA' else 'protein_compartment']]['id']})
    return result


def append_references(old,metadata,batch):
    from vhcell.shared_stock_encoding_v2 import REFERENCE_PAIRS,REFERENCE_CONTRACT_SHA256
    refs=[dict(ref,counts=dict(ref['counts'])) for ref in old]
    accepted=metadata['reference_contracts'];owners=metadata['owners']
    if len(refs)!=80 or len(accepted)!=41 or len(owners)!=41 or contract_digest(accepted)!=REFERENCE_CONTRACT_SHA256:
        raise ValueError('Exact80prefix and41same-row encoding contracts required')
    for c,owner,(gene,nm,npid) in zip(accepted,owners,REFERENCE_PAIRS):
        record=batch['records'][nm]
        if ((c['symbol'],c['RNA_accession'],c['protein_accession'])!=(gene,nm,npid)
                or owner['gene']!=gene or owner.get('functional_stock_identity_validated')is not False
                or record.get('passed')is not True or record.get('reference_contract_sha256')!=contract_digest(c)
                or record['facts'].get('complete_encoding_matches_annotation_and_MANE')is not True):
            raise ValueError('Every supplemental body must have its exact complete accepted CDS')
        for kind,accession,length,counts,sha in [('RNA',nm,c['RNA_length'],c['RNA_U_counts'],c['RNA_U_sha256']),
                ('protein',npid,c['protein_length'],c['AA_counts'],c['protein_sha256'])]:
            refs.append({'event':gene+'_'+kind,'kind':kind,'reference':accession,'length':length,'counts':dict(counts),'sequence_sha256':sha})
    if refs[:80]!=old or len({r['event'] for r in refs})!=162:raise ValueError('Old80reference prefix changed')
    return refs


def validate_old_event_prefix(full,compact,accepted_full_sha):
    if (len(full)!=80 or len(compact)!=80 or contract_digest(full)!=accepted_full_sha
            or [{k:event[k]for k in ('name','reaction','product')}for event in full]!=compact):
        raise ValueError('Both full source80 identity and compact legacy80 cost identity required')


def contracts():
    """Authorized metadata intake only; no arrays, native model or optimizer."""
    verify_map(FIXED_PINS);old=base().contracts();accepted=read(ROOT/ENCODING_SUMMARY);plan=read(ROOT/ENCODING_PLAN)
    metadata=accepted['metadata']
    if (accepted.get('passed')is not True or accepted.get('protocol_sha256')!=FIXED_PINS[ENCODING_PLAN]
            or accepted.get('metadata_contract_sha256')!=plan['metadata_contract_sha256']
            or contract_digest(metadata)!=plan['metadata_contract_sha256'] or accepted['batch'].get('passed')is not True
            or accepted.get('functional_stock_identity_validated')is not False):
        raise ValueError('Accepted complete41encoding metadata required')
    refs=append_references(old['references'],metadata,accepted['batch']);all_events=expected_events(read(ROOT/REGISTRY))
    lookup={e['name']:e for e in all_events};events=[lookup[r['event']] for r in refs]
    validate_old_event_prefix(events[:80],old['events'],metadata['event_order']['first80_sha256_before'])
    zero=read(ROOT/ZERO_PROOF)
    if zero.get('passed')is not True or zero.get('source_sha256')!=base().FIXED_PINS[base().SOURCE]:raise ValueError('Exact zero-RNA proof required')
    indices=zero['zero_transcription_indices'];zero_columns=[i for i,e in enumerate(all_events) if int(e['reaction'][3:])in indices]
    selected=[next(i for i,e in enumerate(all_events) if e['name']==r['event']) for r in refs]
    if len(all_events)!=278 or len(zero_columns)!=36 or len(set(selected))!=162:raise ValueError('Exact278/36/162 mapping required')
    return {'schema':'cytoplasmic_resource_metadata_v4','events':events,'old80_cost_events':old['events'],
        'old80_full_event_sha256':metadata['event_order']['first80_sha256_before'],'references':refs,'all_columns':all_events,
        'selected_columns':selected,'zero_columns':zero_columns,'old80_reference_sha256':contract_digest(old['references']),
        'conditions':list(base().CONDITIONS),'times':list(base().TIMES),'dry_mass_pg':100,
        'functional_stock_identity_validated':False,'source_cell_isoform_assigned':False}


def project_demands(raw,derived,flags,selected,zeros,expected_old80):
    raw,derived,flags=np.asarray(raw),np.asarray(derived),np.asarray(flags)
    if (raw.shape!=(6,10,278) or derived.shape!=raw.shape or raw.dtype!=np.dtype('<f8') or derived.dtype!=raw.dtype
            or flags.shape!=raw.shape or flags.dtype!=np.dtype('uint8') or not np.isfinite(raw).all()
            or not np.isfinite(derived).all() or np.any(flags&0xf0) or np.any(flags&3)
            or not np.array_equal((flags&4)!=0,raw<0) or len(zeros)!=36 or len(set(zeros))!=36
            or any(type(i)is not int or not 0<=i<278 for i in zeros)
            or len(selected)!=162 or len(set(selected))!=162
            or any(type(i)is not int or not 0<=i<278 for i in selected)):
        raise ValueError('Complete finite278 source arrays/flags and exact maps required')
    others=[i for i in range(278)if i not in zeros]
    if (np.any(flags[:,:,others]) or np.any(raw[:,:,others]<0)
            or not np.array_equal(raw[:,:,others].view(np.uint64),derived[:,:,others].view(np.uint64))
            or np.any(derived[:,:,zeros].view(np.uint64)!=0) or np.any(derived<0)):
        raise ValueError('Only36registered unconditional+0 columns may waive raw flags')
    result=derived[:,:,selected].copy(order='C')
    if array_digest(result[:,:,:80])!=expected_old80:raise ValueError('Accepted first80rate bits changed')
    return result,{'passed':True,'old80_bits_unchanged':True,'old80_data_sha256':expected_old80,
        'selected_data_sha256':array_digest(result),'raw_flags_unchanged':True,
        'zero_columns':list(zeros),'raw_snapshot_audit_passed':False,'source_states_or_rates_recomputed':False}


def private_files(prefix,expected):
    prefix=Path(prefix)
    if prefix.is_symlink() or prefix.resolve()!=prefix or not prefix.is_dir():raise ValueError('Canonical accepted private root required')
    s=prefix.stat()
    if s.st_uid!=os.getuid() or s.st_mode&0o777!=0o700 or set(p.name for p in prefix.iterdir())!=set(expected):raise ValueError('Exact accepted owned700 private files required')
    for name,record in expected.items():
        p=prefix/name;s=p.lstat()
        if p.is_symlink() or not p.is_file() or s.st_uid!=os.getuid() or s.st_nlink!=1 or s.st_mode&0o777!=0o600 or s.st_size!=record['bytes'] or digest(p)!=record['sha256']:
            raise ValueError('Accepted private bytes/modes changed')


def old_bindings():
    first=previous().authenticate_old_private();summary=read(ROOT/OLD_SUMMARY)
    old_new=previous().journal_inventory(previous().PRIVATE)
    if old_new!=summary['private_journal']['inventory']:raise ValueError('Accepted V3new75files changed')
    return {'V2_inventory_sha256':first['inventory_sha256'],'V3_inventory_sha256':contract_digest(old_new),'operator_hashes':first['operator_hashes']}


def intake(plan):
    authenticate(plan);metadata=contracts()
    if contract_digest(metadata)!=plan['metadata_contract_sha256']:raise ValueError('Registered metadata contract changed')
    bindings=old_bindings();view=read(ROOT/ALL_BIRTHS)
    if view.get('passed')is not True or view.get('raw_snapshot_audit_passed')is not False:raise ValueError('Accepted derived view, failed raw snapshot required')
    source=Path(view['source_private_path']);private_files(source,view['source_private_artifacts'])
    prefix=Path(view['private_journal']['path']);private_files(prefix,view['private_journal']['files'])
    raw=np.load(source/'rates_mol_s.npy',allow_pickle=False);flags=np.load(source/'flags.npy',allow_pickle=False)
    derived=np.load(prefix/'derived_births_mol_s.npy',allow_pickle=False)
    source_meta=read(source/'metadata.json')
    if source_meta['contract']['columns']!=metadata['all_columns'] or array_digest(derived)!=view['derivation']['derived_array_sha256']:
        raise ValueError('Accepted all278 event metadata/data changed')
    projected,report=project_demands(raw,derived,flags,metadata['selected_columns'],metadata['zero_columns'],OLD80_DATA_SHA)
    return {'metadata':metadata,'births':projected,'requests':requests(projected),'raw_flags':flags,
        'derivation':report,'old_bindings':bindings,'source_view_sha256':FIXED_PINS[ALL_BIRTHS]}


def requests(rates):
    rates=np.asarray(rates)
    if rates.dtype.kind not in 'biuf' or rates.shape[-1:]!=(162,) or not np.isfinite(rates).all() or np.any(rates<0):raise ValueError('Finite nonnegative162requests required')
    with np.errstate(over='raise',invalid='raise'):converted=rates.astype('<f8')*3.6e16
    if not np.isfinite(converted).all():raise ValueError('Converted request overflow')
    return converted


def joint_witness(certificate,q,include_fluxes=False):
    from vhcell.joint_resources import joint_flux_witness
    return joint_flux_witness(certificate,q,include_fluxes=include_fluxes)


def admissions(certificate,rates,maximum):
    rates,maximum=np.asarray(rates),np.asarray(maximum)
    if rates.shape!=(6,10,162)or maximum.shape!=(162,)or not np.isfinite(rates).all()or np.any(rates<0)or not np.array_equal(rates.max(axis=(0,1)),maximum):raise ValueError('Exact162sampled maximum required')
    controls=[np.zeros(162),*[np.eye(162)[i]*maximum for i in range(162)],maximum,*rates.reshape(-1,162)]
    reports=[joint_witness(certificate,q,include_fluxes=False)for q in controls];good=[r for r in reports if r['admitted']]
    return {'passed':len(good)==224,'witnesses':len(reports),'sampled_maximum_weights':reports[163].get('endpoint_weights'),
        'zero_axis_control_indices':np.flatnonzero(maximum==0).tolist(),
        'maximum_weight_sum':max((r['sum_endpoint_weights']for r in good),default=0.),
        'maximum_balance_residual':max((r['maximum_balance_residual']for r in good),default=0.),
        'maximum_incremental_per_event':max((max(r['incremental_balance_per_event'])for r in good),default=0.),
        'first_failure':next(({'index':i,'report':r}for i,r in enumerate(reports)if not r['admitted']),None),
        'request_scope':'Sixty registered joint requests+sampled componentwise maximum, not a continuous envelope.'}


@lru_cache(maxsize=5)
def allowed(group):
    if group=='endpoints':return frozenset(f'{c}_{i}{suffix}'for c in CONTEXTS for i in range(80,162)for suffix in ('.json','_zero.npy','_peak.npy'))
    if group=='operators':return frozenset(c+suffix for c in CONTEXTS for suffix in ('_csr.npz','_bounds.npy','.json'))
    if group=='proofs':return frozenset(c+suffix for c in CONTEXTS for suffix in ('.log','_worker.json','_supervisor.json'))
    if group=='batches':return frozenset(f'{b["context"]}_{b["offset"]}{suffix}'for b in batches()for suffix in ('.log','_worker.json','_supervisor.json'))
    if group=='demands':return frozenset(('births_mol_s.npy','requests_mmol_gDW_h.npy','raw_flags.npy','provenance.json'))
    raise ValueError('Registered subjournal required')


def create_journal(prefix):
    prefix=Path(prefix)
    if prefix.parent.resolve()!=prefix.parent or prefix.parent.stat().st_uid!=os.getuid():raise ValueError('Canonical owned private parent required')
    prefix.mkdir(mode=0o700)
    for group in GROUP_CAPS:(prefix/group).mkdir(mode=0o700)


def scan_journal(prefix,hash_files):
    prefix=Path(prefix)
    if prefix.is_symlink():raise ValueError('Private aliases forbidden')
    if not prefix.exists():return {},0
    s=prefix.stat()
    if not prefix.is_dir()or prefix.resolve()!=prefix or s.st_uid!=os.getuid()or s.st_mode&0o777!=0o700:raise ValueError('Owned canonical700 journal required')
    if set(p.name for p in prefix.iterdir())!=set(GROUP_CAPS):raise ValueError('Exact five private subdirectories required')
    entries={};logical,allocated=s.st_size,s.st_blocks*512
    for group,cap in GROUP_CAPS.items():
        directory=prefix/group;s=directory.lstat()
        if directory.is_symlink()or not directory.is_dir()or s.st_uid!=os.getuid()or s.st_mode&0o777!=0o700:raise ValueError('Owned700 subdirectory required')
        gl,ga=s.st_size,s.st_blocks*512
        for path in directory.iterdir():
            st=path.lstat()
            if path.name not in allowed(group)or path.is_symlink()or not path.is_file()or st.st_uid!=os.getuid()or st.st_nlink!=1 or st.st_mode&0o777!=0o600:
                raise ValueError('Only registered exclusive600 returns allowed')
            record={'bytes':st.st_size,'allocated_bytes':st.st_blocks*512}
            if hash_files:record['sha256']=digest(path)
            entries[str(path.relative_to(prefix))]=record;gl+=st.st_size;ga+=st.st_blocks*512
        if max(gl,ga)>cap:raise ValueError('Private subjournal cap')
        logical+=gl;allocated+=ga
    if max(logical,allocated)>JOURNAL_CAP:raise ValueError('Private64MiB logical/allocated cap')
    return entries,max(logical,allocated)


def journal_inventory(prefix):return scan_journal(prefix,True)[0]
def journal_stat_usage(prefix):return scan_journal(prefix,False)[1]
def journal_usage(prefix):return journal_stat_usage(prefix)


def write_private(prefix,relative,payload,maximum=2097152):
    prefix=Path(prefix);parts=Path(relative).parts
    if len(parts)!=2 or parts[0]not in GROUP_CAPS or parts[1]not in allowed(parts[0])or len(payload)>maximum:
        raise ValueError('Registered bounded private payload required')
    block=os.statvfs(prefix).f_frsize;needed=((len(payload)+block-1)//block)*block+block
    if journal_stat_usage(prefix)+needed>JOURNAL_CAP:raise ValueError('Private return cannot fit64MiB')
    directory=prefix/parts[0];group_used=max(directory.stat().st_size+sum(p.stat().st_size for p in directory.iterdir()),
        directory.stat().st_blocks*512+sum(p.stat().st_blocks*512 for p in directory.iterdir()))
    if group_used+needed>GROUP_CAPS[parts[0]]:raise ValueError('Private return cannot fit its subjournal')
    with os.fdopen(os.open(prefix/relative,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb')as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    return {'bytes':len(payload),'sha256':digest(prefix/relative)}


def save_array(prefix,relative,array):
    array=np.asarray(array)
    if array.dtype.kind not in 'biufc' or array.nbytes>2097152:raise ValueError('Bounded nonobject numeric return required')
    stream=io.BytesIO();np.lib.format.write_array(stream,array,version=(1,0),allow_pickle=False)
    return write_private(prefix,relative,stream.getvalue())


def save_endpoint(prefix,context,index,endpoint):
    if context not in CONTEXTS or type(index)is not int or index not in range(80,162):raise ValueError('Only new82axis returns may be written')
    name=f'{context}_{index}';observed={}
    for kind,key in [('zero','_zero_fluxes'),('peak','_capacity_fluxes')]:
        if key in endpoint:observed[kind]=save_array(prefix,'endpoints/'+name+'_'+kind+'.npy',endpoint[key])
    public={k:v for k,v in endpoint.items()if not k.startswith('_')}
    if isinstance(public.get('exact_fixed_zero_elimination'),dict):
        public['exact_fixed_zero_elimination']={k:{'count':len(ids),'ordered_IDs_SHA256':hashlib.sha256(encoded(ids)).hexdigest()}
            for k,ids in public['exact_fixed_zero_elimination'].items()}
    write_private(prefix,'endpoints/'+name+'.json',encoded({'endpoint':public,'observed_arrays':observed,
        'elimination_scope':'Reconstruct exact nativefixed/other161 task-drain zeros from the registered common operator.'}),16384)


def require_fresh_batch(prefix,context,offset):
    for index in validate_batch(context,offset):
        for suffix in ('.json','_zero.npy','_peak.npy'):
            path=Path(prefix)/'endpoints'/f'{context}_{index}{suffix}'
            if path.exists()or path.is_symlink():raise FileExistsError('Returned artifact forbids repeated LP')


def save_demands(selected,expected,plan):
    records={
        'births_mol_s.npy':save_array(PRIVATE,'demands/births_mol_s.npy',selected['births']),
        'requests_mmol_gDW_h.npy':save_array(PRIVATE,'demands/requests_mmol_gDW_h.npy',selected['requests']),
        'raw_flags.npy':save_array(PRIVATE,'demands/raw_flags.npy',selected['raw_flags'])}
    write_private(PRIVATE,'demands/provenance.json',encoded({'schema':'cytoplasmic_demands_v4',
        'protocol_sha256':expected,'input_sha256':plan['input_sha256'],'metadata_contract_sha256':plan['metadata_contract_sha256'],
        'contract':selected['metadata'],'arrays':records,'derivation':selected['derivation'],'old_bindings':selected['old_bindings'],
        'source_view_sha256':selected['source_view_sha256'],'conditions':selected['metadata']['conditions'],'times':selected['metadata']['times']}))
    return records


def load_demands(prefix,expected_file_sha,expected_values):
    path=Path(prefix)/'demands'/'births_mol_s.npy'
    if digest(path)!=expected_file_sha:raise ValueError('Pre-model demand file changed')
    value=np.load(path,allow_pickle=False);expected=np.asarray(expected_values)
    if value.shape!=(6,10,162)or value.dtype!=np.dtype('<f8')or expected.shape!=value.shape or expected.dtype!=value.dtype or not np.array_equal(value.view(np.uint64),expected.view(np.uint64)):
        raise ValueError('Pre-model demand RAMbits changed')
    return value


def numeric_metadata(matrix,bounds,ids,mets,audits):
    # Pure metadata hashing is independent of old fixed80 file namespaces.
    return previous().previous().operator_metadata(matrix,bounds,ids,mets,audits)


def prove_embedding(old,new):
    from vhcell.operator_embedding import OperatorEmbedding
    if len(old['metadata']['audits'])!=80 or len(new['metadata']['audits'])!=162 or new['metadata']['audits'][:80]!=old['metadata']['audits']:
        raise ValueError('Every old80audit/body must remain identical')
    return OperatorEmbedding(old['matrix'],old['bounds'],old['metadata']['metabolite_ids'],old['metadata']['reaction_ids'],
        new['matrix'],new['bounds'],new['metadata']['metabolite_ids'],new['metadata']['reaction_ids'])


def old_operator(context):
    # This accepted reader is used ONLY on the immutable oldV2 operator root.
    return previous().previous().load_operator(previous().OLD_PRIVATE,context)


def store_operator(context,operator,embedding,expected,plan):
    matrix,bounds=operator['matrix'],operator['bounds'];metadata=operator['metadata']
    stream=io.BytesIO();np.savez(stream,data=matrix.data.astype('<f8'),indices=matrix.indices.astype('<u4'),
        indptr=matrix.indptr.astype('<u4'),shape=np.asarray(matrix.shape,dtype='<i8'))
    write_private(PRIVATE,f'operators/{context}_csr.npz',stream.getvalue(),8388608)
    save_array(PRIVATE,f'operators/{context}_bounds.npy',np.asarray(bounds,dtype='<f8'))
    old=old_operator(context)
    metadata={**metadata,'schema':'cytoplasmic_operator_v4','context':context,'protocol_sha256':expected,
        'metadata_contract_sha256':plan['metadata_contract_sha256'],
        'embedding':{'old_shape':list(embedding.old_shape),'new_shape':list(embedding.new_shape),
            'row_indices':list(embedding.row_indices),'column_indices':list(embedding.column_indices),
            'new_column_indices':list(embedding.new_column_indices),'old_operator_hashes':old['metadata']['hashes'],
            'old80_audits_sha256':contract_digest(old['metadata']['audits'])}}
    write_private(PRIVATE,f'operators/{context}.json',encoded(metadata))
    return metadata


def load_operator(context):
    from scipy.sparse import csr_matrix
    metadata=read(PRIVATE/'operators'/f'{context}.json')
    with np.load(PRIVATE/'operators'/f'{context}_csr.npz',allow_pickle=False)as arrays:
        if set(arrays.files)!={'data','indices','indptr','shape'}:raise ValueError('Numeric CSR return required')
        matrix=csr_matrix((arrays['data'],arrays['indices'],arrays['indptr']),shape=tuple(arrays['shape']))
    bounds=np.load(PRIVATE/'operators'/f'{context}_bounds.npy',allow_pickle=False)
    observed=numeric_metadata(matrix,bounds,metadata['reaction_ids'],metadata['metabolite_ids'],metadata['audits'])
    if any(metadata.get(k)!=v for k,v in observed.items()):raise ValueError('New common operator bytes/metadata disagree')
    operator={'matrix':matrix,'bounds':bounds,'metadata':metadata};embedding=prove_embedding(old_operator(context),operator)
    record=metadata['embedding']
    if (record['row_indices']!=list(embedding.row_indices)or record['column_indices']!=list(embedding.column_indices)
            or record['new_column_indices']!=list(embedding.new_column_indices)):
        raise ValueError('Persisted exact embedding map changed')
    return operator,embedding


def require_operator_gates(records,expected,metadata_hashes,metadata_sha=None):
    if set(records)!=set(CONTEXTS)or set(metadata_hashes)!=set(CONTEXTS):raise ValueError('Both context operator gates required')
    for context,record in records.items():
        if (record.get('passed')is not True or record.get('context')!=context or record.get('protocol_sha256')!=expected
                or record.get('embedding_passed')is not True or record.get('all_pins_unchanged_after')is not True
                or record.get('operator_metadata_sha256')!=metadata_hashes[context]
                or metadata_sha is not None and record.get('metadata_contract_sha256')!=metadata_sha):
            raise ValueError('Both complete authenticated operator proofs must precede any LP')


def operator_gates(expected,plan):
    records={c:read(PRIVATE/'proofs'/(c+'_worker.json'))for c in CONTEXTS}
    hashes={c:digest(PRIVATE/'operators'/(c+'.json'))for c in CONTEXTS}
    require_operator_gates(records,expected,hashes,plan['metadata_contract_sha256'])
    for context in CONTEXTS:
        operator,embedding=load_operator(context)
        if operator['metadata']['protocol_sha256']!=expected or operator['metadata']['metadata_contract_sha256']!=plan['metadata_contract_sha256']:
            raise ValueError('Persisted operator protocol binding changed')
    return hashes


def context_tools():
    import cobra
    import scipy.io
    # Only definitions are imported; the old two-context load_models is not used.
    if digest(ROOT/'scripts/reproduce_metabolism.py')!=read(ROOT/OLD_PLAN)['input_sha256']['scripts/reproduce_metabolism.py']:
        raise ValueError('Unchanged Human2 medium implementation required')
    return cobra,scipy.io,load(ROOT/'scripts/reproduce_metabolism.py','unchanged_hams_medium_only')


def load_context(context):
    if context not in CONTEXTS:raise ValueError('One registered native context required')
    cobra,scipy,medium=context_tools()
    if context==CONTEXTS[0]:
        model=cobra.io.read_sbml_model(str(ROOT/'artifacts/metabolism/human2.xml'))
        report=medium.apply_hams_regression_medium(model,ROOT/'artifacts/metabolism/human2_tasks.txt')
        if report['unresolved']:raise ValueError('Unchanged Human2 QC medium unresolved')
        return model
    values=scipy.loadmat(str(ROOT/'artifacts/metabolism/mcf10a_regp20.mat'),variable_names=['GP_model_20perc_bounds'])
    return cobra.io.mat.from_mat_struct(values['GP_model_20perc_bounds'],model_id='GP_model_20perc_bounds')


def build_operator(context,refs):
    from cobra.util.array import create_stoichiometric_matrix
    from vhcell.task_assembly_v3 import assemble_reference_tasks
    model=load_context(context);union,audits=assemble_reference_tasks(model,refs)
    if union is not model:raise ValueError('One owned native model only')
    matrix=create_stoichiometric_matrix(union,array_type='lil').tocsr();matrix.sort_indices()
    bounds=np.asarray([r.bounds for r in union.reactions],dtype='<f8')
    metadata=numeric_metadata(matrix,bounds,[r.id for r in union.reactions],[m.id for m in union.metabolites],audits)
    if list(matrix.shape)!=SHAPES[context]or len(audits)!=162:raise ValueError('Registered162 common operator dimensions required')
    operator={'matrix':matrix,'bounds':bounds,'metadata':metadata}
    embedding=prove_embedding(old_operator(context),operator)
    return union,operator,embedding


def reconstruct_endpoints(context,operator,embedding):
    old=old_operator(context);recovery=read(ROOT/previous().ELIGIBILITY)['unacknowledged_axis57']
    old_endpoints=previous().reconstruct_endpoints(previous().OLD_PRIVATE,previous().PRIVATE,context,old,recovery)
    endpoints=[]
    for original in old_endpoints:
        endpoint=dict(original)
        for key in ('_zero_fluxes','_capacity_fluxes'):
            lifted=embedding.lift(original[key]);embedding.verify_lift(original[key],lifted);endpoint[key]=lifted
        endpoint['_reaction_ids']=operator['metadata']['reaction_ids'];endpoint['_stoichiometry']=operator['matrix'];endpoints.append(endpoint)
    for index in range(80,162):
        name=f'{context}_{index}';record=read(PRIVATE/'endpoints'/(name+'.json'));endpoint=dict(record['endpoint'])
        audit=operator['metadata']['audits'][index]
        if any(endpoint.get(k)!=audit[k]for k in ('translation_reaction','delivery_reaction')):raise ValueError('New endpoint owner remapped')
        for kind,key in [('zero','_zero_fluxes'),('peak','_capacity_fluxes')]:
            path=PRIVATE/'endpoints'/(name+'_'+kind+'.npy')
            if digest(path)!=record['observed_arrays'][kind]['sha256']:raise ValueError('New exposed endpoint changed')
            endpoint[key]=np.load(path,allow_pickle=False)
        base().validate_endpoint(endpoint,len(operator['metadata']['reaction_ids']))
        endpoint['_reaction_ids']=operator['metadata']['reaction_ids'];endpoint['_stoichiometry']=operator['matrix'];endpoints.append(endpoint)
    return endpoints


def journal_budget(block=4096):
    def rounded(n):return ((n+block-1)//block)*block
    vectors=sum(82*2*rounded(SHAPES[c][1]*8+256)for c in CONTEXTS)
    endpoints=vectors+164*rounded(16384)+65536
    if endpoints>GROUP_CAPS['endpoints']or sum(GROUP_CAPS.values())+6*65536>JOURNAL_CAP:
        raise ValueError('Every registered returned array/record must fit before any LP')
    return {'endpoint_allocated_upper_bytes':endpoints,'vector_allocated_upper_bytes':vectors,
        'all_group_caps_plus_directory_reserve':sum(GROUP_CAPS.values())+6*65536,'block_bytes':block}


def reserve_next_endpoint(context):
    journal_budget(os.statvfs(PRIVATE).f_frsize)
    directory=PRIVATE/'endpoints';block=os.statvfs(PRIVATE).f_frsize
    need=2*((SHAPES[context][1]*8+256+block-1)//block)*block+16384+3*block
    used=max(directory.stat().st_size+sum(p.stat().st_size for p in directory.iterdir()),
        directory.stat().st_blocks*512+sum(p.stat().st_blocks*512 for p in directory.iterdir()))
    if used+need>GROUP_CAPS['endpoints']or journal_stat_usage(PRIVATE)+need>JOURNAL_CAP:
        raise ValueError('Full next exposed endpoint pair/JSON cannot fit; no LP call')


def source_bindings():
    binding=old_bindings();view=read(ROOT/ALL_BIRTHS)
    private_files(Path(view['source_private_path']),view['source_private_artifacts'])
    private_files(Path(view['private_journal']['path']),view['private_journal']['files'])
    return binding


def cpu_seconds():
    own,children=resource.getrusage(resource.RUSAGE_SELF),resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime+own.ru_stime+children.ru_utime+children.ru_stime


def own_RSS():return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')


def live_floors(reservation):
    policy=reservation['policy'];used=journal_stat_usage(PRIVATE)
    other=sum(value for name,value in policy.get('new_private_caches',{}).items()if name!=str(PRIVATE))
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()if line.startswith('MemAvailable:'))
    if memory<LIMITS['live_MemAvailable_bytes']or shutil.disk_usage(ROOT).free-reservation['remaining_project_bytes']-(JOURNAL_CAP-used)-other<policy['minimum_filesystem_free_bytes']:
        raise ValueError('Live memory/filesystem floor')


def live_probe(reservation):
    last=[None]
    def probe():
        if cpu_seconds()>LIMITS['CPU_seconds']or own_RSS()>LIMITS['RSS_bytes']:raise ValueError('Fast cumulative CPU/RSS guard')
        now=time.monotonic()
        if last[0]is None or now-last[0]>=1.:live_floors(reservation);last[0]=now
    return probe


def resources(plan,extra=0,prelaunch=False):
    controller=load(ROOT/'scripts/launch_cytoplasmic_resources_v4.py','cyto162_budget_only')
    code=sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())
    project=sum(p.stat().st_size for p in ROOT.rglob('*')if p.is_file());free=shutil.disk_usage(ROOT).free
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()if line.startswith('MemAvailable:'))
    private=journal_stat_usage(PRIVATE)
    forecast=controller.budget_forecast(read(ROOT/POLICY),code=code+extra,project=project+extra,free=free-extra,memory=memory,private=private,prelaunch=prelaunch)
    return {'code_bytes':code+extra,'project_bytes':project+extra,'root_free_bytes':free-extra,
        'MemAvailable_bytes':memory,'private_bytes':private,'reaped_family_CPU_seconds':cpu_seconds(),**forecast}


def guard(plan,protocol,expected,prelaunch=False):
    authenticate(plan)
    if digest(protocol)!=expected:raise ValueError('Frozen162 profile changed')
    for name,checksum in plan['approval_sha256'].items():
        if digest(ROOT/name)!=checksum or read(ROOT/name).get('passed')is not True:raise ValueError('Passed162 approval changed')
    if cpu_seconds()>LIMITS['CPU_seconds']or own_RSS()>LIMITS['RSS_bytes']:raise ValueError('Boundary CPU/RSS limit')
    source_bindings();journal_inventory(PRIVATE)
    return resources(plan,prelaunch=prelaunch)


def write_project(path,value,plan):
    payload=encoded(value)
    if str(path.relative_to(ROOT))not in plan['phase_files']or len(payload)>plan['project_output_caps'][path.name]or sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())+len(payload)>plan['maximum_code_bytes']:
        raise ValueError('Complete phase or public cap; all prior returns retained')
    with path.open('xb')as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())


def stored_metadata(plan,expected,manifest_sha):
    manifest_path=ROOT/RUN_DIRECTORY/'manifest.json'
    if digest(manifest_path)!=manifest_sha:raise ValueError('Externally supplied pre-model manifest seal changed')
    manifest=read(manifest_path)
    value=read(PRIVATE/'demands'/'provenance.json')
    if (manifest['protocol_sha256']!=expected or manifest['input_sha256']!=plan['input_sha256']
            or manifest['metadata_contract_sha256']!=plan['metadata_contract_sha256']
            or value['protocol_sha256']!=expected or value['input_sha256']!=plan['input_sha256']
            or value['metadata_contract_sha256']!=plan['metadata_contract_sha256']
            or contract_digest(value['contract'])!=plan['metadata_contract_sha256']or value['arrays']!=manifest['arrays']):
        raise ValueError('Persisted pre-model metadata contract required')
    return value


def child_command(protocol,expected,context,offset=None,manifest_sha=None):
    if context not in CONTEXTS:raise ValueError('Registered context required')
    if not re.fullmatch('[0-9a-f]{64}',str(manifest_sha)):raise ValueError('Parent-provided pre-model manifest SHA required')
    command=[str(ROOT/'.venv/bin/python'),'-B',str(ROOT/'scripts/run_python.py'),'-B',
        str(ROOT/'scripts/run_cytoplasmic_resources_v4.py'),'--run',str(protocol),'--sha256',expected,
        '--manifest-sha256',manifest_sha]
    if offset is None:return command+['--operator-only',context]
    validate_batch(context,offset);return command+['--axis-batch',context,'--offset',str(offset)]


def supervise_child(watch,context,offset,command,boundary):
    group,name,limits=('proofs',context,OPERATOR_LIMITS)if offset is None else('batches',f'{context}_{offset}',BATCH_LIMITS)
    try:
        result=watch.supervised(command,PRIVATE/group/(name+'.log'),wall_seconds=limits['wall_seconds'],grace_seconds=5,
            probe=live_probe({**boundary,'policy':read(ROOT/POLICY)}),log_cap=limits['log_bytes'])
    except Exception as error:
        result={'passed':False,'supervisor_error':type(error).__name__+': '+str(error),'owned_descendants_remaining_at_exit':watch.owned_descendants()}
    result.update(context=context,offset=offset,command=command)
    write_private(PRIVATE,group+'/'+name+'_supervisor.json',encoded(result),limits['receipt_bytes'])
    if result.get('passed')is not True or result.get('owned_descendants_remaining_at_exit')!=[]:
        raise ValueError('Fixed fresh child failed; no retry or adaptive owner removal')
    return result


def run_child(protocol,expected,context,offset=None,manifest_sha=None):
    if context not in CONTEXTS:raise ValueError('One context required')
    axes=[]if offset is None else validate_batch(context,offset)
    plan=read(protocol);require_plan(plan);guard(plan,protocol,expected)
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    limit=OPERATOR_LIMITS if offset is None else BATCH_LIMITS
    resource.setrlimit(resource.RLIMIT_CPU,(limit['CPU_seconds'],limit['CPU_seconds']))
    group,name=('proofs',context)if offset is None else('batches',f'{context}_{offset}')
    receipt=PRIVATE/group/(name+'_worker.json')
    if receipt.exists()or receipt.is_symlink():raise FileExistsError('No child retry/overwrite')
    provenance=stored_metadata(plan,expected,manifest_sha);metadata=provenance['contract']
    if offset is not None:
        # Both registered contexts and parent-persisted data must precede ANY LP.
        hashes=operator_gates(expected,plan);require_fresh_batch(PRIVATE,context,offset)
        births=np.load(PRIVATE/'demands'/'births_mol_s.npy',allow_pickle=False)
        load_demands(PRIVATE,provenance['arrays']['births_mol_s.npy']['sha256'],births)
        if offset!=80:
            prior=read(PRIVATE/'batches'/f'{context}_{offset-8}_worker.json')
            validate_batch_result(prior,expected,context,offset-8,hashes[context],plan['metadata_contract_sha256'])
    else:
        if any((PRIVATE/'operators'/(context+s)).exists()for s in ('_csr.npz','_bounds.npy','.json')):
            raise FileExistsError('No operator construction retry')
    started=time.monotonic();result={'passed':False,'failure':None,'context':context,'offset':offset,
        'protocol_sha256':expected,'metadata_contract_sha256':plan['metadata_contract_sha256'],
        'pre_model_manifest_sha256':manifest_sha,'completed_axes':[]}
    try:
        union,operator,embedding=build_operator(context,metadata['references'])
        if offset is None:
            store_operator(context,operator,embedding,expected,plan)
            result.update(embedding_passed=True,old80_audits_unchanged=True,
                operator_metadata_sha256=digest(PRIVATE/'operators'/(context+'.json')),operator_hashes=operator['metadata']['hashes'])
        else:
            stored,stored_embedding=load_operator(context)
            observed={k:stored['metadata'][k]for k in operator['metadata']}
            if observed!=operator['metadata']or digest(PRIVATE/'operators'/(context+'.json'))!=hashes[context]:
                raise ValueError('LP child rebuilt a different registered operator')
            # The exact numerical map is independently re-proved before LPs.
            prove_embedding(old_operator(context),operator)
            result['operator_metadata_sha256']=hashes[context]
            from vhcell.biosynthesis import capacity_endpoints
            for index in axes:
                guard(plan,protocol,expected);reserve_next_endpoint(context)
                print('New162axis',context,index,metadata['references'][index]['event'],flush=True)
                endpoint=base().pure_endpoint(union,operator['metadata']['audits'],index,
                    base().objective_scale(metadata['references'][index]),capacity_endpoints)
                save_endpoint(PRIVATE,context,index,endpoint)
                base().validate_endpoint(endpoint,len(operator['metadata']['reaction_ids']))
                if ([r.id for r in union.reactions]!=operator['metadata']['reaction_ids']
                        or not np.array_equal(np.asarray([r.bounds for r in union.reactions],dtype='<f8').view(np.uint64),operator['bounds'].view(np.uint64))):
                    raise ValueError('Pure-axis helper did not restore common bounds/order')
                result['completed_axes'].append(index);del endpoint;gc.collect();guard(plan,protocol,expected)
        result['passed']=True
    except Exception as error:result['failure']={'type':type(error).__name__,'message':str(error)}
    try:guard(plan,protocol,expected);result['all_pins_unchanged_after']=True
    except Exception as error:result.update(passed=False,final_guard_error=type(error).__name__+': '+str(error))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    result.update(elapsed_seconds=time.monotonic()-started,CPU_seconds=usage.ru_utime+usage.ru_stime,peak_RSS_bytes=usage.ru_maxrss*1024)
    write_private(PRIVATE,group+'/'+name+'_worker.json',encoded(result),limit['receipt_bytes'])
    print(json.dumps({'passed':result['passed'],'context':context,'offset':offset,'receipt_sha256':digest(receipt)}),flush=True)
    return int(not result['passed'])


def validate_batch_result(record,expected,context,offset,operator_sha,metadata_sha):
    if (record.get('passed')is not True or record.get('protocol_sha256')!=expected or record.get('context')!=context
            or record.get('offset')!=offset or record.get('completed_axes')!=validate_batch(context,offset)
            or record.get('operator_metadata_sha256')!=operator_sha or record.get('metadata_contract_sha256')!=metadata_sha
            or record.get('all_pins_unchanged_after')is not True):raise ValueError('Exact fixed new-axis receipt required')


def run(protocol,expected):
    plan=read(protocol);require_plan(plan);before=guard(plan,protocol,expected,prelaunch=True);output=ROOT/RUN_DIRECTORY
    if any(path.exists()or path.is_symlink()for path in (output,PRIVATE)):raise ValueError('Fresh162source outputs required')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(3000,3000))
    output.mkdir();create_journal(PRIVATE);started=time.monotonic()
    result={'schema':'cytoplasmic_resources_result_v4','passed':False,'failure':None,'protocol_sha256':expected,
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'contexts':{},'operator_gates':{},'completed_batches':[],
        'old_vectors_lifted_RAM_only':320,'new_vectors_registered':328,'parent_native_models_constructed':0,
        'raw_snapshot_audit_passed':False,'functional_stock_identity_validated':False,'source_cell_isoform_assigned':False,
        'new_expression_or_RHS_or_ODE_or_HTTP_calls':0,'continuous_envelope_claimed':False,'metabolic_feedback':False,'exact_optimality_claimed':False}
    try:
        selected=intake(plan);arrays=save_demands(selected,expected,plan)
        write_project(output/'manifest.json',{'protocol_sha256':expected,'input_sha256':plan['input_sha256'],
            'approval_sha256':plan['approval_sha256'],'metadata_contract_sha256':plan['metadata_contract_sha256'],
            'resources_before':before,'arrays':arrays,'derivation':selected['derivation'],
            'old_bindings':selected['old_bindings'],'operator_gates_before_any_LP':CONTEXTS,
            'journal_budget':journal_budget(os.statvfs(PRIVATE).f_frsize)},plan)
        manifest_sha=digest(output/'manifest.json');result['pre_model_manifest_sha256']=manifest_sha
        watch=load(ROOT/'scripts/supervise_lm_payloads.py','owned162_child_watchdog')
        for context in CONTEXTS:
            boundary=guard(plan,protocol,expected);print('Operator-only gate',context,flush=True)
            supervise_child(watch,context,None,child_command(protocol,expected,context,manifest_sha=manifest_sha),boundary)
        hashes=operator_gates(expected,plan)
        # Parent numeric revalidation of BOTH contexts completes before the
        # first --axis-batch command can be constructed or launched.
        result['operator_gates']=hashes
        for batch in batches():
            context,offset=batch['context'],batch['offset'];boundary=guard(plan,protocol,expected)
            operator_gates(expected,plan);load_demands(PRIVATE,arrays['births_mol_s.npy']['sha256'],selected['births'])
            print('Starting fixed162 batch',context,offset,flush=True)
            supervise_child(watch,context,offset,child_command(protocol,expected,context,offset,manifest_sha),boundary)
            record=read(PRIVATE/'batches'/f'{context}_{offset}_worker.json')
            validate_batch_result(record,expected,context,offset,hashes[context],plan['metadata_contract_sha256'])
            result['completed_batches'].append(batch);guard(plan,protocol,expected)
        from vhcell.joint_resources import prepare_joint_certificate
        births=load_demands(PRIVATE,arrays['births_mol_s.npy']['sha256'],selected['births']);converted=requests(births)
        stored=np.load(PRIVATE/'demands'/'requests_mmol_gDW_h.npy',allow_pickle=False)
        if not np.array_equal(stored.view(np.uint64),converted.view(np.uint64)):raise ValueError('Converted pre-model demand bits changed')
        for context in CONTEXTS:
            guard(plan,protocol,expected);operator,embedding=load_operator(context)
            endpoints=reconstruct_endpoints(context,operator,embedding)
            certificate=prepare_joint_certificate(endpoints,operator['matrix'],operator['bounds'])
            report=admissions(certificate,converted,converted.max(axis=(0,1)))
            result['contexts'][context]={'capacities':[e['capacity']for e in endpoints],'operator_hashes':operator['metadata']['hashes'],**report}
            if not report['passed']:raise ValueError('Unchanged448joint primal witnesses did not all pass')
            del endpoints,certificate,operator;gc.collect();guard(plan,protocol,expected)
        result.update(passed=True,derivation=selected['derivation'],demand_array_files=arrays,
            references_columns=['event','kind','reference','length','sequence_sha256'],
            references_rows=[[r[k]for k in ('event','kind','reference','length','sequence_sha256')]for r in selected['metadata']['references']])
    except Exception as error:result['failure']={'type':type(error).__name__,'message':str(error)}
    try:result['resources_after']=guard(plan,protocol,expected);result['all_pins_unchanged_after']=True
    except Exception as error:result.update(passed=False,integrity_or_resource_failure=type(error).__name__+': '+str(error))
    try:result['private_journal']={'path':str(PRIVATE),'inventory':journal_inventory(PRIVATE),'maximum_logical_or_allocated_bytes':journal_stat_usage(PRIVATE)}
    except Exception as error:result.update(passed=False,private_inventory_failure=type(error).__name__+': '+str(error))
    result.update(elapsed_seconds=time.monotonic()-started,reaped_family_CPU_seconds=cpu_seconds(),
        preservation_scope='Only new328exposed vectors stored; acceptedold320RAMlifted. Helper-internal withheld arrays unavailable; old57originalJSON/status/objective remain unavailable.')
    write_project(output/'summary.json',result,plan)
    print(json.dumps({'passed':result['passed'],'failure':result['failure'],'summary_sha256':digest(output/'summary.json')}),flush=True)
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--operator-only',choices=CONTEXTS);parser.add_argument('--axis-batch',choices=CONTEXTS);parser.add_argument('--offset',type=int)
    args=parser.parse_args()
    if args.operator_only is not None and (args.axis_batch is not None or args.offset is not None):parser.error('Exactly one child mode')
    if (args.axis_batch is None)!=(args.offset is None):parser.error('Axis context/offset together')
    if (args.operator_only is not None or args.axis_batch is not None)and not re.fullmatch('[0-9a-f]{64}',str(args.manifest_sha256)):
        parser.error('Child mode requires externally supplied manifest SHA')
    raise SystemExit(run_child(args.run,args.sha256,args.operator_only,manifest_sha=args.manifest_sha256)if args.operator_only is not None else
        run_child(args.run,args.sha256,args.axis_batch,args.offset,args.manifest_sha256)if args.axis_batch is not None else run(args.run,args.sha256))
