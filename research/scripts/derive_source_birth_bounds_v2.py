#!/usr/bin/env python3
"""Bound the captured analytic EGF pair; never construct a model or solve."""
import argparse
from fractions import Fraction
import hashlib
import importlib.util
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
import xml.etree.ElementTree as ET

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
PHASE='source_birth_bounds_v2'
RESULT='results/source_birth_bounds_v2.json'
RESULT_CAP=131072
PRIVATE=Path('/home/ubuntu/.cache/vhcell-analytic-source-binding-v1')
CASES=('EGF_1nM','EGF_1nM_tight')
ANCHORS=('constructor_C0','scales','solver_Q0','entry_C0')
POLICY='results/resource_budget_phase_v54.json'
SOURCE='data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
SOURCE_WORKER='scripts/run_analytic_source_binding_v1.py'
SOURCE_PLAN='models/analytic_source_binding_v1.json'
SOURCE_SUMMARY='runs/analytic_source_binding_v1/summary.json'
SOURCE_REVIEW='results/analytic_source_binding_saved_review_v1.json'
SOURCE_CLOSURE='results/analytic_source_binding_preservation_v1.json'
RESOURCE_WORKER='scripts/run_cytoplasmic_resources_v4.py'
RESOURCE_PLAN='models/cytoplasmic_resources_v4.json'
RESOURCE_METADATA_SHA='8667edbc622abce4aff4c246a87daf9d4bf69159bb51fd98ceeda02c5672277b'
HISTORY='results/source_birth_bounds_static_failure_v1.json'
HISTORY_FILES=('src/vhcell/source_birth_structure.py','tests/test_source_birth_structure.py','docs/SOURCE_BIRTH_STRUCTURE.md',
    'scripts/derive_source_birth_bounds_v1.py','tests/test_source_birth_bounds_v1.py','docs/SOURCE_BIRTH_BOUNDS_PLAN.md',
    'code_history/review_source_birth_bounds_root_v1.py','code_history/review_source_birth_bounds_saved_v1.py')
APPROVALS=('results/source_birth_bounds_root_review_v2.json','results/source_birth_bounds_prelaunch_review_v2.json')
LIMITS={'CPU_seconds':60,'whole_wall_seconds':75,'RSS_bytes':536870912,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
FIXED_PINS={
    POLICY:'f61c51bd227cef16ff41ae07c7a72416bda16fcea5c6ba2d047a8fbe0fcd4911',
    HISTORY:'f6b3ff4421656122c50ea0965b0dcf64b4f8c95795fe9f21443989a9e245e0cd',
    SOURCE:'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    SOURCE_WORKER:'cc82f30e6c6c5fbc2c74df14d13f12f60631d84297a44a3dac47bfa61b197967',
    SOURCE_PLAN:'d80adde5bc1533fc62fb3c4ce9091cca42a275d490670f53f07927b35ff16975',
    SOURCE_SUMMARY:'0436cc88ab788a3b729690933a4d1c36418fb3bd34dde04768236d92eec32260',
    SOURCE_REVIEW:'af81e47d553a3fb6c4b955fa0073f78282da833b08af3f6a7a09cf63c9245495',
    SOURCE_CLOSURE:'c16f602b540bd4f40956f18058d7caa191b18e77be045164fc35fa278226cbd5',
    RESOURCE_WORKER:'2693ccdf57b3ff73533175f6415b63f21ced1324a9a9e9af6f9994242ae663e0',
    RESOURCE_PLAN:'f4704aff5b433a0e94b37f9537fed299215f40e49a08d9d476ab8c3b2020b8f5',
    'results/source_invariant_registry_v1.json':'8400f1c4f5a5bb6c2ff5d5156c0a5311f7d6c482e264269e26404398b2886327',
    'src/vhcell/source_invariants.py':'91a5a0493716dfed8518bc2972474bea5b811bd71dff34c4dc78d633dd0c7c00',
    'src/vhcell/birth_comparison_bounds.py':'2f97c886d104197789333b2db31398adaf51430693829f95ee30120dd46edb02',
    'tests/test_birth_comparison_bounds.py':'067bdccf49e74a4925916f5497f3deae504ba60ae831940cf1025e5bce47df85',
    'docs/BIRTH_COMPARISON_BOUNDS.md':'90d468897d99527238fa7ae5c2a81e65c5433a337053d40d719c5098f6975678'}
AUTHOR_FILES=('scripts/derive_source_birth_bounds_v2.py','tests/test_source_birth_bounds_v2.py','docs/SOURCE_BIRTH_BOUNDS_PLAN_V2.md')
BINDER_FILES=('src/vhcell/source_birth_structure_v2.py','tests/test_source_birth_structure_v2.py','docs/SOURCE_BIRTH_STRUCTURE_V2.md')
ROOT_PRODUCER='code_history/review_source_birth_bounds_root_v2.py'
PHASE_FILES=(*BINDER_FILES,*AUTHOR_FILES,ROOT_PRODUCER,
    'code_history/review_source_birth_bounds_saved_v2.py','results/source_birth_bounds_saved_review_v2.json',
    'models/source_birth_bounds_draft_v2.json','models/source_birth_bounds_v2.json',*APPROVALS,RESULT,
    'docs/SOURCE_BIRTH_BOUNDS_V2_RESULT.md','results/source_birth_bounds_preservation_v2.json')
INPUTS=(*FIXED_PINS,*BINDER_FILES,*AUTHOR_FILES,ROOT_PRODUCER)
PARAMETER_ORDER=('kon','koff','alpha','beta','decay','kappa','eif4e_Km')


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(65536),b''):checksum.update(block)
    return checksum.hexdigest()


def read(path):return json.loads(Path(path).read_text())
def encoded(value):return (json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
def contract_digest(value):return hashlib.sha256((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()).hexdigest()
def data_digest(value):return hashlib.sha256(value.tobytes(order='C')).hexdigest()


def profile_contract():
    """Constants only: no source contract or private anchor activation."""
    return {'schema':PHASE,'maximum_code_bytes':393216,'result_path':RESULT,'maximum_result_bytes':RESULT_CAP,
        'limits':dict(LIMITS),'conditions':list(CASES),'source_sha256':FIXED_PINS[SOURCE],
        'resource_metadata_contract_sha256':RESOURCE_METADATA_SHA,'new_private_bytes':0,
        'retained_anchor_scope':'Captured analytic EGF pair only; no original six-case initializer certification.',
        'coefficient_interpretation':'Exact real ODE with Fraction.from_float(float(authenticated XML text)) primitive constants and actual binary entry anchors.',
        'domain_assumptions':['Forward regular source-time continuation from captured reference_time0.',
            'Isolated promoter/sole linear RNA loss and caller-proved Hill factors in[0,1].',
            'EIF4E remains nonnegative throughout; no full-network positivity or global existence proof.'],
        'native_floating_RHS_or_solver_enclosure_claimed':False,'raw_decimal_ODE_equivalence_claimed':False,
        'source_physical_clock_or_isoform_identity_validated':False}


def require_plan(plan,frozen=True):
    if (any(plan.get(k)!=v for k,v in profile_contract().items())or plan.get('status')not in ('DRAFT','FROZEN')
            or set(plan.get('input_sha256',{}))!=set(INPUTS)or plan.get('phase_files')!=list(PHASE_FILES)
            or not re.fullmatch('[0-9a-f]{64}',str(plan.get('metadata_contract_sha256','')))):
        raise ValueError('Exact lazy source-bound profile, input map and16-file phase required')
    if frozen and (plan['status']!='FROZEN'or set(plan.get('approval_sha256',{}))!=set(APPROVALS)):
        raise ValueError('Root and peer frozen approvals required')


def verify_map(mapping):
    for name,sha in mapping.items():
        path=ROOT/name
        if (Path(name).is_absolute()or'..'in Path(name).parts or path.is_symlink()or not path.is_file()
                or not path.resolve().is_relative_to(ROOT)or digest(path)!=sha):raise ValueError('Pinned public input changed: '+name)


def authenticate(plan):
    """Public bytes only; preparation never opens the existing private journal."""
    if any(plan['input_sha256'].get(n)!=h for n,h in FIXED_PINS.items()):raise ValueError('Required fixed source pin changed')
    verify_map(plan['input_sha256']);verify_map(FIXED_PINS);authenticate_history()
    analytic=read(ROOT/SOURCE_PLAN);parent=read(ROOT/analytic['source_protocol'])
    registry=read(ROOT/'results/source_invariant_registry_v1.json');resource_plan=read(ROOT/RESOURCE_PLAN)
    for value in (analytic,parent,resource_plan):
        verify_map(value['input_sha256']);verify_map(value['approval_sha256'])
    verify_map(registry['input_sha256']);verify_map(registry['software_sha256'])
    closure=read(ROOT/SOURCE_CLOSURE)
    for name,size,sha in closure['entries']:
        verify_map({name:sha})
        if (ROOT/name).stat().st_size!=size:raise ValueError('Closed source evidence size changed')
    summary=read(ROOT/SOURCE_SUMMARY);review=read(ROOT/SOURCE_REVIEW)
    if (analytic['status']!='FROZEN'or resource_plan['status']!='FROZEN'
            or resource_plan['metadata_contract_sha256']!=RESOURCE_METADATA_SHA
            or summary.get('passed')is not True or summary.get('all_pins_unchanged_after')is not True
            or summary.get('completed_conditions')!=list(CASES)
            or review.get('passed')is not True or review.get('original_D_Q0_Centry_and_projected_order_bits_verified')is not True
            or review.get('all_pins_and_parent_private_unchanged_before_after')is not True
            or review.get('protocol_sha256')!=FIXED_PINS[SOURCE_PLAN]or review.get('summary_sha256')!=FIXED_PINS[SOURCE_SUMMARY]
            or closure.get('preservation_passed')is not True or closure.get('source_comparison_passed')is not True
            or closure.get('private_and_parent_files_unchanged')is not True or closure.get('owned_descendants_remaining')!=[]
            or closure.get('private_files')!=25 or closure.get('private_path')!=str(PRIVATE)
            or closure.get('independent_review_sha256')!=FIXED_PINS[SOURCE_REVIEW]
            or closure.get('private_inventory_summary_sha256')!=FIXED_PINS[SOURCE_SUMMARY]):
        raise ValueError('Accepted source/anchor/readback execution and independent seals required')


def authenticate_history():
    """Bind the failed first intake and all eight unchanged source artifacts."""
    verify_map({HISTORY:FIXED_PINS[HISTORY]});old=read(ROOT/HISTORY)
    if (old.get('schema')!='source_birth_bounds_static_failure_v1'or old.get('static_metadata_intake_attempts')!=1
            or old.get('draft_or_frozen_profile_created')is not False or old.get('private_anchor_arrays_read')!=0
            or old.get('ceilings_instantiated')is not False or old.get('native_RHS_rate_ODE_LP_HTTP_constructor_calls')!=0
            or old.get('original_held_files_unchanged')is not True or set(old.get('entries',{}))!=set(HISTORY_FILES)):
        raise ValueError('Preserved first-version static failure scope required')
    for name,record in old['entries'].items():
        verify_map({name:record['sha256']})
        if (ROOT/name).stat().st_size!=record['bytes']:raise ValueError('Original held source size changed')
    return {'receipt_sha256':FIXED_PINS[HISTORY],'preserved_files':8,'original_held_files_unchanged':True}


def verify_approvals(plan,expected):
    for name,sha in plan['approval_sha256'].items():
        verify_map({name:sha});value=read(ROOT/name)
        if value.get('passed')is not True:raise ValueError('Passed approval required')


def binary_coefficient(record):
    if Fraction(record['literal'])!=Fraction(record['fraction']):raise ValueError('Nominal source literal/fraction disagreement')
    value=float(record['literal'])
    if not math.isfinite(value):raise ValueError('Source primitive must have finite binary64 interpretation')
    return Fraction.from_float(value)


def runtime_constant_contract(xml):
    """Reproduce the pinned prior readback-check digest, not a new getter call."""
    model=next(n for n in ET.fromstring(xml)if n.tag.rsplit('}',1)[-1]=='model');records=[]
    for group,attribute,kind in [('listOfParameters','value','parameter'),('listOfCompartments','size','compartment')]:
        for node in next(n for n in model if n.tag.rsplit('}',1)[-1]==group):
            value=float(node.get(attribute))
            if node.get('constant','true')!='true'or not math.isfinite(value):raise ValueError('Finite fixed readback constants required')
            records.append([kind,node.get('id'),value])
    return {'parameter_count':sum(r[0]=='parameter'for r in records),'compartment_count':sum(r[0]=='compartment'for r in records),
        'ordered_runtime_constants_sha256':hashlib.sha256(json.dumps(records,separators=(',',':'),allow_nan=False).encode()).hexdigest(),'passed':True}


def private_names():
    fields=(*ANCHORS,'birth_rates','full_concentrations','native_setter_readback','point_full_derivatives',
        'point_inputs','point_reduced_derivatives','solver_coordinates','solver_times')
    return {case+'_'+field+'.npy'for case in CASES for field in fields}|{'metadata.json'}


def contracts():
    """Root-gated PUBLIC metadata/structure activation; no private values."""
    verify_map(FIXED_PINS);authenticate_history()
    spec=importlib.util.spec_from_file_location('held162_public_contract',ROOT/RESOURCE_WORKER)
    resource_worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(resource_worker)
    metadata=resource_worker.contracts()
    if contract_digest(metadata)!=RESOURCE_METADATA_SHA:raise ValueError('Accepted162 public reference/event metadata changed')
    events=metadata['events'];owners=[]
    if len(events)!=162:raise ValueError('Exact162 event order required')
    for left,right in zip(events[::2],events[1::2]):
        if (not re.fullmatch('vTC[0-9]+',left['reaction'])or right['reaction']!='vTL'+left['reaction'][3:]
                or left['gene']!=right['gene']or left['name']!=left['gene']+'_RNA'or right['name']!=right['gene']+'_protein'):
            raise ValueError('Source-owned paired RNA/protein event order required')
        owners.append([int(left['reaction'][3:]),left['gene'],right['product']])
    from vhcell.source_birth_structure_v2 import bind_birth_structure
    xml=(ROOT/SOURCE).read_bytes();structure=bind_birth_structure(xml,owners,expected_source_sha256=FIXED_PINS[SOURCE])
    if (structure['counts']!={'owners':81,'literal_zero_factor':66,'single_hill4':13,'or_hill4':2}
            or [[r['index'],r['gene'],r['product']]for r in structure['rows']]!=owners):
        raise ValueError('Exact covered81 structures/families required')
    summary=read(ROOT/SOURCE_SUMMARY);analytic=read(ROOT/SOURCE_PLAN);inventory=summary['private_journal']['inventory']
    if set(inventory)!=private_names()or summary['private_journal']['path']!=str(PRIVATE):raise ValueError('Exact25-file captured source inventory required')
    conditions=analytic['conditions']
    if ([c['name']for c in conditions]!=list(CASES)or[c['rtol']for c in conditions]!=[1e-7,1e-9]
            or any(c['transcription_off']or c['EGF_initial_nM']!=1 for c in conditions)):
        raise ValueError('Only captured analytic EGF pair is eligible')
    source_model=next(n for n in ET.fromstring(xml)if n.tag.rsplit('}',1)[-1]=='model')
    source_species=[n.get('id')for group in source_model if group.tag.rsplit('}',1)[-1]=='listOfSpecies'for n in group]
    return {'schema':'source_birth_bound_metadata_v2','events':events,'owners':owners,'structure':structure,'native_species':source_species,
        'prior_static_failure_sha256':FIXED_PINS[HISTORY],
        'source_runtime_constants':runtime_constant_contract(xml),'anchor_inventory':inventory,
        'anchor_events':analytic['events'],'anchor_conditions':conditions,'source_reference_metadata_sha256':RESOURCE_METADATA_SHA,
        'source_protocol_sha256':FIXED_PINS[SOURCE_PLAN],'source_summary_sha256':FIXED_PINS[SOURCE_SUMMARY]}


def authenticate_private(prefix,expected):
    prefix=Path(prefix);st=prefix.lstat()
    if (prefix.is_symlink()or not stat.S_ISDIR(st.st_mode)or stat.S_IMODE(st.st_mode)!=0o700 or st.st_uid!=os.getuid()
            or set(expected)!=private_names()):raise ValueError('Exact existing private25-file owned0700 journal required')
    found={}
    for path in sorted(prefix.iterdir()):
        s=path.lstat()
        if (path.name not in expected or not stat.S_ISREG(s.st_mode)or path.is_symlink()or s.st_nlink!=1
                or s.st_uid!=os.getuid()or stat.S_IMODE(s.st_mode)!=0o600):raise ValueError('Existing private owned0600 regular file required')
        found[path.name]={'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'sha256':digest(path)}
    if found!=expected:raise ValueError('Entire existing private inventory changed before anchor parsing')
    return found


def validate_anchors(arrays,species,events8):
    if (set(arrays)!=set(CASES)or len(species)!=1204 or len(set(species))!=1204 or len(events8)!=8
            or species[-8:]!=['cumulative_'+e['name']+'_birth_reference'for e in events8]):
        raise ValueError('Exact full1196+8 source order and both captured cases required')
    first=None
    for case in CASES:
        value=arrays[case]
        if set(value)!=set(ANCHORS):raise ValueError('Four explicit captured entry arrays required')
        for a in value.values():
            if not isinstance(a,np.ndarray)or a.dtype!=np.dtype('<f8')or a.shape!=(1204,)or not np.isfinite(a).all():
                raise ValueError('Finite real float64 full1204 anchor required')
        raw,scales,q0,entry=(value[k]for k in ANCHORS)
        if (np.any(scales<=0)or raw[-8:].tobytes()!=np.zeros(8,dtype='<f8').tobytes()
                or q0.tobytes()!=(raw*scales).tobytes()or entry.tobytes()!=(q0/scales).tobytes()):
            raise ValueError('Captured actual C0 -> D*C0 -> Q0/D bits required')
        if first is not None and any(value[k].tobytes()!=first[k].tobytes()for k in ANCHORS):
            raise ValueError('Both captured analytic cases must have identical actual anchor bits')
        first=value
    return arrays[CASES[0]]['entry_C0'].copy()


def instantiate_bounds(entry,species,structure,events):
    from vhcell.birth_comparison_bounds import comparison_bounds,outward_float64_upper
    if (not isinstance(entry,np.ndarray)or entry.dtype!=np.dtype('<f8')or entry.shape!=(1204,)or not np.isfinite(entry).all()
            or len(species)!=1204 or len(set(species))!=1204):raise ValueError('Finite real full1204 entry/order required before scalar conversion')
    if structure.get('passed')is not True or len(structure['rows'])!=81 or len(events)!=162:
        raise ValueError('Source-proved81 owner rows and162 events required')
    positions={name:i for i,name in enumerate(species)};rows=[];vector=[];values=[];parameters=[];by_value={};by_parameter={}
    def ledger(record):
        binary=binary_coefficient(record);literal=record['literal']
        if literal not in by_value:
            by_value[literal]=len(values);values.append([literal,str(Fraction(record['fraction'])),str(binary)])
        item=[record['id'],by_value[literal]]
        if record['id']in by_parameter:
            index=by_parameter[record['id']]
            if parameters[index]!=item:raise ValueError('Shared primitive has conflicting source value')
        else:index=len(parameters);by_parameter[record['id']]=index;parameters.append(item)
        return index,binary
    for i,row in enumerate(structure['rows']):
        gene=row['gene'];index=row['index'];left,right=events[2*i:2*i+2]
        if ((left['name'],left['gene'],left['reaction'],left['product'])!=(gene+'_RNA',gene,'vTC'+str(index),'m_'+gene)
                or(right['name'],right['gene'],right['reaction'],right['product'])!=(gene+'_protein',gene,'vTL'+str(index),row['product'])
                or row['species']!={'active':'ag_'+gene,'inactive':'ig_'+gene,'RNA':'m_'+gene,'EIF4E':'EIF4E'}):
            raise ValueError('Exact structural species and source event identity required')
        parameter_indices=[];primitive={}
        for name in PARAMETER_ORDER:
            slot,value=ledger(row['parameters'][name]);parameter_indices.append(slot);primitive[name]=value
        slot,volume=ledger(row['volume']);parameter_indices.append(slot)
        family=row['transcription']['family']
        if family not in ('literal_zero_factor','single_hill4','or_hill4'):raise ValueError('Proved transcription family required')
        effective=Fraction(0)if family=='literal_zero_factor'else primitive['beta']
        expected_nominal=Fraction(0)if family=='literal_zero_factor'else Fraction(row['parameters']['beta']['fraction'])
        if Fraction(row['transcription']['induced_term_upper_fraction'])!=expected_nominal:
            raise ValueError('Effective induction upper term must follow the structural factor proof')
        # Positive binary K values preserve the exact even-power Hill proof.
        for term in row['transcription']['hill_terms']:
            if binary_coefficient(term['K'])<=0 or binary_coefficient(term['exponent'])!=4:raise ValueError('Binary Hill denominator/exponent domain')
            ledger(term['K']);ledger(term['exponent'])
        if entry[positions['EIF4E']]<0:raise ValueError('Captured EIF4E entry is outside the assumed regular nonnegative domain')
        bound=comparison_bounds(active0=float(entry[positions['ag_'+gene]]),inactive0=float(entry[positions['ig_'+gene]]),
            rna0=float(entry[positions['m_'+gene]]),kon=primitive['kon'],koff=primitive['koff'],alpha=primitive['alpha'],
            beta=effective,decay=primitive['decay'],kappa=primitive['kappa'],volume=volume,eif4e_Km=primitive['eif4e_Km'])
        rows.append([index,gene,family,parameter_indices,*[str(getattr(bound,k))for k in ('A','B','M','TC','TL')]])
        vector.extend(outward_float64_upper(getattr(bound,k))for k in ('TC','TL'))
    numeric=np.asarray(vector,dtype='<f8')
    return {'columns':['index','gene','family','parameter_indices','A','B','M','TC','TL'],'rows':rows,
        'primitive_order':[*PARAMETER_ORDER,'volume'],'parameter_columns':['id','value_index'],'parameters':parameters,
        'value_columns':['raw_decimal_text','nominal_exact_fraction','binary64_exact_fraction'],'values':values,
        'event_order':[e['name']for e in events],'outward_upper_mol_s':vector,'outward_float64_data_sha256':data_digest(numeric),
        'exact_fraction_serialization':'Fraction.__str__: integer or numerator/positive_denominator; no decimal narrowing.',
        'structure_sha256':contract_digest(structure),'both_cases_share_bounds':True}


def intake(plan):
    metadata=contracts()
    if contract_digest(metadata)!=plan['metadata_contract_sha256']:raise ValueError('Frozen source-bound public metadata changed')
    inventory=authenticate_private(PRIVATE,metadata['anchor_inventory'])
    try:result=read_captured_anchors(metadata)
    except Exception as error:
        try:authenticate_private(PRIVATE,inventory)
        except Exception as after:
            raise ValueError(type(error).__name__+': '+str(error)+'; final private authentication: '+str(after))from error
        raise
    authenticate_private(PRIVATE,inventory)
    return {**result,'captured_private_path':str(PRIVATE),'private_inventory':inventory,
        'all25_private_files_authenticated_before_after':True}


def read_captured_anchors(metadata):
    recorded=read(PRIVATE/'metadata.json');analytic=read(ROOT/SOURCE_PLAN)
    if (recorded['protocol_sha256']!=FIXED_PINS[SOURCE_PLAN]or recorded['input_sha256']!=analytic['input_sha256']
            or recorded['source_sha256']!=FIXED_PINS[SOURCE]or recorded['events']!=metadata['anchor_events']
            or recorded['times']!=analytic['times']or set(recorded['cases'])!=set(CASES)
            or len(metadata['native_species'])!=1196 or set(recorded['species'][:1196])!=set(metadata['native_species'])):
        raise ValueError('Captured initializer metadata provenance changed')
    for case,condition in zip(CASES,metadata['anchor_conditions']):
        evidence=recorded['cases'][case]
        if (evidence['condition']!=condition or evidence['reference_time']!=0. or evidence['entry_level']!='original full Q0/D'
                or evidence['runtime_constants']!=metadata['source_runtime_constants']):
            raise ValueError('Prior source-code/receipt/runtime constant digest binding required')
    # Authentication of all25 files precedes ANY NPY interpretation. Only the
    # eight entry arrays are loaded; trajectories/point/rate arrays stay opaque.
    arrays={case:{field:np.load(PRIVATE/(case+'_'+field+'.npy'),allow_pickle=False)for field in ANCHORS}for case in CASES}
    entry=validate_anchors(arrays,recorded['species'],metadata['anchor_events'])
    bound=instantiate_bounds(entry,recorded['species'],metadata['structure'],metadata['events'])
    return {'bounds':bound,'anchor_read_files':[case+'_'+field+'.npy'for case in CASES for field in ANCHORS],
        'metadata_file':'metadata.json','runtime_constant_binding':metadata['source_runtime_constants'],
        'captured_species_order_sha256':contract_digest(recorded['species']),
        'captured_order_scope':'Authenticated actual JIT order with exact source1196 identifier set and original8counter tail.',
        'structure_counts':metadata['structure']['counts'],'reference_metadata_sha256':RESOURCE_METADATA_SHA,
        'actual_entry_reference_time':0.,'actual_entry_interpretation':'Captured full solver Q0/D, never a returned t0 row.',
        'EIF4E_nonnegative_continuation':'Assumed for the regular interval, not proved from a sampled trajectory.',
        'original_six_case_initializers_certified':False,'raw_decimal_model_equivalence_claimed':False,
        'native_rounded_RHS_or_solver_enclosure_claimed':False,'physical_clock_or_isoform_join_claimed':False}


def budget_forecast(policy,*,code,project,free,memory,prelaunch=False):
    cap=policy['open_phases'][PHASE]['maximum_complete_project_bytes']
    other=sum(v['remaining_bytes']for n,v in policy['open_phases'].items()if n!=PHASE)
    remaining=cap-code+other+policy['reserved_future_output_bytes'];private=sum(policy.get('new_private_caches',{}).values())
    if code<0 or code>cap or project+remaining>=policy['maximum_project_path_visible_bytes']or free-remaining-private<policy['minimum_filesystem_free_bytes']:
        raise ValueError('Complete phase/project/free floor with all current future reservations')
    if memory<(LIMITS['prelaunch_MemAvailable_bytes']if prelaunch else LIMITS['live_MemAvailable_bytes']):raise ValueError('Available memory floor')
    return {'remaining_project_bytes':remaining,'reserved_private_bytes':private}


def resources(plan,extra=0,prelaunch=False):
    """Public accounting only; never inspect even stat metadata of anchors."""
    code=sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())+extra
    project=sum(p.stat().st_size for p in ROOT.rglob('*')if p.is_file())+extra;free=shutil.disk_usage(ROOT).free-extra
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()if line.startswith('MemAvailable:'))
    rss=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE');usage=resource.getrusage(resource.RUSAGE_SELF)
    if rss>LIMITS['RSS_bytes']or usage.ru_utime+usage.ru_stime>LIMITS['CPU_seconds']:raise ValueError('Artifact audit CPU/RSS cap')
    forecast=budget_forecast(read(ROOT/POLICY),code=code,project=project,free=free,memory=memory,prelaunch=prelaunch)
    return {'complete_phase_bytes_plus_pending':code,'project_bytes_plus_pending':project,'free_bytes_after_pending':free,
        'MemAvailable_bytes':memory,'RSS_bytes':rss,'CPU_seconds':usage.ru_utime+usage.ru_stime,**forecast}


def run(protocol,expected):
    plan=read(protocol);require_plan(plan);authenticate(plan);verify_approvals(plan,expected)
    if digest(protocol)!=expected:raise ValueError('Frozen bound protocol changed')
    output=ROOT/RESULT
    if output.exists()or output.is_symlink():raise FileExistsError('One fresh artifact audit only')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    before=resources(plan,prelaunch=True);started=time.monotonic()
    result={'schema':'source_birth_bound_result_v2','passed':False,'failure':None,'protocol_sha256':expected,
        'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'coefficient_interpretation':plan['coefficient_interpretation'],
        'domain_assumptions':plan['domain_assumptions'],'resources_before':before,
        'native_RHS_rate_ODE_LP_HTTP_constructor_calls':0,'new_private_bytes':0,
        'prior_static_failure_sha256':FIXED_PINS[HISTORY],'original_V1_held_artifacts_preserved':8}
    try:
        result.update(intake(plan));authenticate(plan);verify_approvals(plan,expected)
        if digest(protocol)!=expected:raise ValueError('Protocol changed after saved derivation')
        result.update(all_public_pins_unchanged_after=True,elapsed_seconds=time.monotonic()-started)
        # A late floor failure becomes a failed receipt. It is not repeated by
        # the bounded exclusive writer, which still enforces hard byte caps.
        result['resources_after']=resources(plan,extra=len(encoded(result)))
        result['passed']=True
    except Exception as error:result['failure']={'type':type(error).__name__,'message':str(error)}
    payload=encoded(result)
    if len(payload)>RESULT_CAP:
        result={k:result[k]for k in ('schema','protocol_sha256','input_sha256','approval_sha256','metadata_contract_sha256')}
        result.update(passed=False,failure={'type':'ResultCapError','message':'Exact candidate result exceeded fixed public cap; original inputs unchanged.'},
            unretained_candidate_bytes=len(payload),unretained_candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload=encoded(result)
    spent=sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())
    if len(payload)>RESULT_CAP or spent+len(payload)>plan['maximum_code_bytes']:raise ValueError('Hard result/complete-phase cap before exclusive output')
    with os.fdopen(os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb')as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'passed':result['passed'],'result_sha256':digest(output),'result_bytes':len(payload)}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();raise SystemExit(run(args.run,args.sha256))
