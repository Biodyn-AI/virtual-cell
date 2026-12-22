#!/usr/bin/env python3
"""Conditional eight-owner primal feasibility; no expression feedback or fitting."""
import argparse
from copy import deepcopy
import gc
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
NAMES=('PTEN_RNA','PTEN_protein','DUSP6_RNA','DUSP6_protein','SPRY2_RNA','SPRY2_protein','PIK3C2A_RNA','PIK3C2A_protein')
EVENTS=[dict(name=n,reaction=r,product=p) for n,r,p in zip(NAMES,
    ('vTC102','vTL102','vTC92','vTL92','vTC68','vTL68','vTC81','vTL81'),
    ('m_PTEN','PTEN','m_DUSP6','MKP3','m_SPRY2','Sp','m_PIK3C2A','PI3K2'))]
CONDITIONS=('no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight','EGF_1nM_SPRY2_TCoff','EGF_1nM_SPRY2_TCoff_tight')
TIMES=(0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.)
CONTEXTS=['Human2_Ham_QC','MCF10A_REGP'];COLUMNS=[12764,6678];ROWS=[8382,4807]
DRY_MASS_PG=100.
SOURCE='data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
SOURCE_PLAN='models/four_gene_expression_v1.json';SOURCE_SUMMARY='runs/four_gene_expression_v1/summary.json'
SOURCE_REVIEW='results/four_gene_expression_saved_review_v1.json'
SOURCE_CLOSURE='results/four_gene_expression_preservation_v1.json'
SOURCE_LAUNCH='runs/four_gene_expression_v1_launch.json';SOURCE_EXIT='runs/four_gene_expression_v1_exit.json'
SOURCE_FULL=Path('/home/ubuntu/.cache/vhcell-four-gene-expression-v1')
OLD='models/three_gene_resource_v1.json';OLD_SUMMARY='runs/three_gene_resources_v1/summary.json'
OLD_FOUR='models/pten_dusp6_resource_protocol_v1.json'
ENCODING='results/pik3c2a_encoding_v1.json';SPRY='results/spry2_reference_encoding_v1.json'
MATH_HELPER='scripts/replay_pancreas_saved_v2.py'
POLICY='results/resource_budget_phase_v39.json'
JOURNAL=Path('/home/ubuntu/.cache/vhcell-four-gene-resource-v1');JOURNAL_CAP=3145728;METADATA_CAP=65536
FIXED_PINS={POLICY:'ee9c0d23b4d03595e30a6c8ac8cb99bdf470449cf85042fc11b0b26ae6b8a00a',
    SOURCE:'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    SOURCE_PLAN:'b492bcb6ee3c9942ab257f892339acee23a00f4418f76830438ef24de2faa97e',
    SOURCE_SUMMARY:'69b27805ec4035808fce1be77f223d0942d3ddf5713a285b8f41c85316516860',
    SOURCE_REVIEW:'8cf449d44a2210b503ae59ba84af89bc45f61310a3c98a1d3b1b88334be246ce',
    SOURCE_CLOSURE:'f8219971d816482c927b4697029874288cdf39406400985c8e2b56854320b868',
    SOURCE_LAUNCH:'3ffcd13108aaa4a314d45b8d96dd23c2bc0a4614437514f8b635760c007da3a4',
    SOURCE_EXIT:'76e987b68629c89eaf5ce0fb717f21fce97a371bf9ece50ac1d18e525777d321',
    OLD:'3cd8e165d1ffc3cf29d650e649a88c7c0a64c7b6b2d4525bc02a544a99124d83',
    OLD_SUMMARY:'837eba3e5f26f22ec72c04a02037481a19edf3815c02a95e3be8f6cf45ca8d46',
    OLD_FOUR:'4f926858581dea5c2b981eb85e302e24333d45f85c8b79fe119593d499e6cd65',
    ENCODING:'71b90abd544e7e3ac7615a00c39d767470d4aab849a26fc53894963326887744',
    'results/pik3c2a_encoding_preservation_v1.json':'c0e17518684e484d669d6f03efc41f0b1612b4e03bc0778d3299bc2fb9b2e396',
    SPRY:'27c9a1fc28e0cf8edc1f6a291b49c48864874d5d280527c8a6de1e142dc7d304',
    MATH_HELPER:'f14f21e80f115da5e93a5227b70d4c3f0078c4692dc4f35d793d6da9eeab7554'}
INPUTS=(*FIXED_PINS,'runs/four_gene_expression_v1/manifest.json','scripts/run_four_gene_resources_v1.py',
    'tests/test_four_gene_resources_v1.py','scripts/launch_four_gene_resources_v1.py',
    'tests/test_four_gene_resources_launcher_v1.py','docs/FOUR_GENE_RESOURCES_PLAN.md',
    'code_history/review_four_gene_resources_root_v1.py','scripts/run_three_gene_resources.py',
    'scripts/run_pten_coupling.py','scripts/reproduce_metabolism.py','src/vhcell/__init__.py',
    'src/vhcell/biosynthesis.py','src/vhcell/rna_biosynthesis.py','src/vhcell/joint_resources.py',
    'src/vhcell/linear_bounds.py','src/vhcell/metabolism.py','scripts/run_python.py',
    'scripts/supervise_lm_payloads.py','requirements.lock.txt')
LIMITS={'CPU_seconds':300,'child_wall_seconds':390,'whole_wall_seconds':420,'RSS_bytes':2684354560,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module
def _tag(node):return node.tag.rsplit('}',1)[-1]
def _child(node,name):return next(n for n in node if _tag(n)==name)


def journal_contract():
    return {'path':str(JOURNAL),'maximum_bytes':JOURNAL_CAP,'maximum_JSON_bytes':METADATA_CAP,
        'returned_vectors':32,'normal_dtype':'float64','columns':dict(zip(CONTEXTS,COLUMNS)),
        'preservation':'All exposed zero/peak arrays before caller assessment; no canonical basis duplicate or compression dependence.'}


def profile_contract():
    return {'schema':'four_gene_resources_v1','run_directory':'runs/four_gene_resources_v1',
        'source_protocol':SOURCE_PLAN,'source_review':SOURCE_REVIEW,'contexts':CONTEXTS,
        'events':EVENTS,'conditions':list(CONDITIONS),'times':list(TIMES),'dry_mass_pg':100,
        'maximum_code_bytes':163840,'journal':journal_contract(),'limits':LIMITS,
        'project_output_caps':{'manifest.json':8192,'summary.json':24576},
        'request_definition':'Literal MathML source birth laws at saved1196 states; TCoff only k2788_1/k2788_2=0; mol/s = extent*1e-9. Per-case10x8<f8C hashes match independent saved review; no original-rate artifact claim.',
        'counter_definition':'Saved last8 nM-reference counters times (Vc*1e-9), independent of reconstructed instantaneous rates; no quadrature or stock inversion.',
        'objective_scale':{'RNA':'reference_length','protein':1,'compute_upper_bound':False},
        'fixed_zero_background':['MAR13082','MAR10062'],'witnesses_per_context':70,
        'quality':'Unchanged generic primal1e-9, literal zero other7 tasks/drains, requested-owner1e-10relative and incremental1e-6 per event; achieved endpoints only.'}


def require_plan(plan):
    if (plan.get('status')!='FROZEN' or any(plan.get(k)!=v for k,v in profile_contract().items())
            or set(plan.get('input_sha256',{}))!=set(INPUTS)
            or [r.get('event') for r in plan.get('references',[])]!=list(NAMES)
            or set(plan.get('birth_rate_ceiling_mol_s',{}))!=set(NAMES)):
        raise ValueError('Exact frozen eight-owner resource schema/contract/dependencies required')


def _input(name):
    path=ROOT/name
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):raise ValueError('Canonical project input required')
    return path


def inherited_pins():
    """Reuse accepted contracts without copying their long input lists in JSON."""
    mappings=[read(ROOT/n)['input_sha256'] for n in [OLD,OLD_FOUR,SOURCE_PLAN]]
    source=read(ROOT/SOURCE_PLAN);mappings.append(source['approval_sha256'])
    parent=read(ROOT/source['parent_V5_protocol']);mappings.append(parent['input_sha256'])
    closure=read(ROOT/SOURCE_CLOSURE)
    if closure.get('preservation_passed') is not True or closure.get('source_numerical_passed') is not True:
        raise ValueError('Closed successful eight-owner source required')
    mappings.append({n:h for n,size,h in closure['entries']})
    combined={}
    for mapping in mappings:
        for name,h in mapping.items():
            if name in combined and combined[name]!=h:raise ValueError('Conflicting inherited input pin')
            combined[name]=h
    return combined


def authenticate(plan):
    pins=dict(inherited_pins())
    for name,h in plan['input_sha256'].items():
        if name in pins and pins[name]!=h:raise ValueError('Conflicting direct/inherited pin')
        pins[name]=h
    if any(plan['input_sha256'].get(n)!=h for n,h in FIXED_PINS.items()):raise ValueError('Required source/chemistry/budget pin changed')
    for name,h in pins.items():
        if digest(_input(name))!=h:raise ValueError('Changed pinned input: '+name)


def reference_contracts(prior,encoding):
    """Copy six accepted owners and append only the exact encoded PIK pair."""
    f=encoding.get('facts',{})
    if ([r['event'] for r in prior]!=list(NAMES[:6]) or encoding.get('passed') is not True
            or encoding.get('source_cell_isoform_assigned') is not False
            or f.get('RNA_accession')!='NM_002645.4' or f.get('RNA_length')!=8428
            or f.get('protein_accession')!='NP_002636.2' or f.get('protein_length')!=1686
            or f.get('complete_encoding_matches_annotation_and_MANE') is not True
            or f.get('RNA_U_sha256')!='c40618d9a93f31df0537fc397c3f11410a6e9a5ea301307e0cc812ac59070aa2'
            or f.get('protein_sha256')!='8dc8f36823d02a26a9acc53898083a85d53dc8fbc861e6adad3c44c19ac1b79b'
            or f.get('RNA_U_counts')!=dict(A=2753,C=1580,G=1587,U=2508)
            or f.get('AA_counts')!=dict(A=96,C=28,D=89,E=101,F=78,G=75,H=38,I=87,K=122,L=197,
                M=29,N=74,P=88,Q=84,R=76,S=148,T=100,V=104,W=19,Y=53)):
        raise ValueError('Exact unresolved-source PIK3C2A reference encoding required')
    refs=deepcopy(prior)
    for event,kind,accession,length,counts,sha in [
        (NAMES[6],'RNA',f['RNA_accession'],8428,f['RNA_U_counts'],f['RNA_U_sha256']),
        (NAMES[7],'protein',f['protein_accession'],1686,f['AA_counts'],f['protein_sha256'])]:
        refs.append(dict(event=event,kind=kind,reference=accession,length=length,counts=dict(counts),sequence_sha256=sha))
    for r in refs:
        if (r['kind']!=('RNA' if r['event'].endswith('_RNA') else 'protein') or type(r['length']) is not int
                or r['length']<=0 or sum(r['counts'].values())!=r['length']
                or any(type(n) is not int or n<0 for n in r['counts'].values())
                or (r['kind']=='RNA' and set(r['counts'])!=set('ACGU'))
                or (r['kind']=='protein' and not set(r['counts'])<=set('ACDEFGHIKLMNPQRSTVWY'))
                or not re.fullmatch('[0-9a-f]{64}',r['sequence_sha256'])):
            raise ValueError('Independent exact sequence composition required')
    return refs


def accepted_references():
    legacy=load(ROOT/'scripts/run_three_gene_resources.py','accepted_six_resource_contract')
    refs=legacy.append_references(read(ROOT/OLD_FOUR)['references'],read(ROOT/SPRY))
    saved=read(ROOT/OLD_SUMMARY)
    identity=[{k:r[k] for k in ['event','reference','length','sequence_sha256']} for r in refs]
    if saved.get('passed') is not True or saved['references']!=identity or saved['cost_vectors']!=ledger(refs,np.zeros(6),names=NAMES[:6])['per_event']:
        raise ValueError('Accepted first-six references or cost vectors changed')
    return reference_contracts(refs,read(ROOT/ENCODING))


def objective_scale(reference):return reference['length'] if reference['kind']=='RNA' else 1


def requests(rates):
    a=np.asarray(rates,dtype=float)
    if a.shape!=(8,) or not np.isfinite(a).all() or np.any(a<0):raise ValueError('Eight finite independent nonnegative requests required')
    return a*3.6e6/(DRY_MASS_PG*1e-12)


def ledger(references,births,*,names=NAMES):
    births=np.asarray(births,float)
    if [r['event'] for r in references]!=list(names) or births.shape!=(len(names),) or not np.isfinite(births).all() or np.any(births<0):
        raise ValueError('Separate nonnegative mol-equivalent births per owner required')
    unit=[];ntp=dict.fromkeys('ACGU',0.);aa={};ppi=charging=gtp=0.
    for r,amount in zip(references,births):
        if r['kind']=='RNA':
            unit.append({'NTP':r['counts'],'PPi':r['length']-1})
            for b,n in r['counts'].items():ntp[b]+=amount*n
            ppi+=amount*(r['length']-1)
        else:
            unit.append({'AA':r['counts'],'charging_ATP_to_AMP':r['length'],'elongation_GTP_to_GDP':2*(r['length']-1)})
            for b,n in r['counts'].items():aa[b]=aa.get(b,0.)+amount*n
            charging+=amount*r['length'];gtp+=amount*2*(r['length']-1)
    return {'event_order':list(names),'birth_mol':births.tolist(),'per_event':unit,'total_NTP_mol':ntp,
        'total_AA_mol':aa,'PPi_mol':ppi,'charging_ATP_to_AMP_mol':charging,'elongation_GTP_to_GDP_mol':gtp,
        'scope':'Own gross births times own reference composition; no processing/recycling credit, RNA/protein pairing or physical isoform assignment.'}


def replay_birth_rates(xml,names,values,case,calculate):
    """Deterministic literal requests, not recovered original RR rate bits."""
    document=ET.fromstring(xml);model=document if _tag(document)=='model' else _child(document,'model')
    if model.get('timeUnits')!='second' or len(names)!=len(set(names)):raise ValueError('Native time/state identities required')
    parameters={p.get('id'):float(p.get('value')) for p in _child(model,'listOfParameters')}
    parameters.update({p.get('id'):float(p.get('size')) for p in _child(model,'listOfCompartments')})
    if case['transcription_off']:
        if not {'k2788_1','k2788_2'}<=parameters.keys():raise ValueError('Exact transcription control coefficients required')
        parameters.update(k2788_1=0.,k2788_2=0.)
    laws={r.get('id'):_child(_child(r,'kineticLaw'),'math') for r in _child(model,'listOfReactions')}
    values=np.asarray(values)
    if values.shape!=(10,len(names)) or not np.isfinite(values).all():raise ValueError('Finite retained native-state matrix required')
    rows=[]
    for row in values:
        environment=parameters|dict(zip(names,map(float,row)))
        rows.append([calculate(laws[e['reaction']],environment.__getitem__)*1e-9 for e in EVENTS])
    rates=np.asarray(rows,dtype='<f8')
    if not np.isfinite(rates).all() or np.any(rates<0):raise ValueError('Literal birth requests outside finite/nonnegative domain')
    return rates


def verify_rate_hashes(rates,expected):
    rates=np.asarray(rates)
    if rates.shape!=(6,10,8) or set(expected)!=set(CONDITIONS):raise ValueError('Complete six-case rate hash grid required')
    for name,values in zip(CONDITIONS,rates):
        if hashlib.sha256(values.astype('<f8').tobytes(order='C')).hexdigest()!=expected[name]:
            raise ValueError('Independent literal request hash changed: '+name)


def source_execution(source,summary,launch,ended):
    """Bind this successful direct-controller source, not the old V5 envelope."""
    approvals=source['approval_sha256']
    command=[str(ROOT/'.venv/bin/python'),'-B',str(ROOT/'scripts/run_python.py'),'-B',
        str(ROOT/'scripts/run_four_gene_expression_v1.py'),'--run',SOURCE_PLAN,'--sha256',FIXED_PINS[SOURCE_PLAN]]
    if (source.get('schema')!='four_gene_expression_v1' or source.get('status')!='FROZEN'
            or launch.get('command')!=command or launch.get('protocol_sha256')!=FIXED_PINS[SOURCE_PLAN]
            or launch.get('approval_sha256')!=approvals or launch.get('source_only') is not True
            or ended.get('passed') is not True or ended.get('controller_returncode')!=0
            or ended.get('stop_reason') is not None or ended.get('owned_descendants_remaining_at_exit')!=[]
            or ended.get('all_input_pins_unchanged') is not True or ended.get('approval_sha256')!=approvals
            or ended.get('launch_sha256')!=FIXED_PINS[SOURCE_LAUNCH]
            or ended.get('summary_sha256')!=FIXED_PINS[SOURCE_SUMMARY]
            or ended.get('protocol_sha256')!=FIXED_PINS[SOURCE_PLAN]
            or summary.get('passed') is not True or summary.get('failure') is not None
            or summary.get('all_pins_unchanged_after') is not True):raise ValueError('Clean accepted source execution required')
    if set(approvals)!={'results/four_gene_expression_root_review_v1.json','results/four_gene_expression_prelaunch_review_v1.json'}:
        raise ValueError('Both source approvals required')
    for name,h in approvals.items():
        if digest(ROOT/name)!=h or read(ROOT/name).get('passed') is not True:raise ValueError('Source approval changed')
    if (launch['resources_before']['MemAvailable_bytes']<7*1024**3 or ended['resources_after']['MemAvailable_bytes']<6*1024**3
            or not math.isfinite(ended['aggregate_RSS_peak_bytes']) or ended['aggregate_RSS_peak_bytes']>2684354560):
        raise ValueError('Source runtime envelope did not pass')


def source_arrays(source,summary):
    journal=summary.get('full_state_journal',{})
    if journal.get('path')!=str(SOURCE_FULL):raise ValueError('Canonical accepted source journal required')
    inventory=private_inventory(SOURCE_FULL,1048576,source=True)
    expected=journal['inventory']
    if set(inventory)!=set(expected):raise ValueError('Complete source journal required')
    for n,r in inventory.items():
        if any(r[k]!=expected[n][k] for k in ['bytes','sha256']):raise ValueError('Source journal bytes changed')
    metadata=read(SOURCE_FULL/'species.json');names=metadata['species']
    if (len(names)!=len(set(names)) or len(names)!=1204 or metadata['shape']!=[10,1204]
            or metadata['times']!=list(TIMES) or metadata['protocol_sha256']!=FIXED_PINS[SOURCE_PLAN]
            or metadata['input_sha256']!=source['input_sha256']
            or names[-8:]!=['cumulative_'+e['name']+'_birth_reference' for e in EVENTS]):
        raise ValueError('Source journal identities/provenance changed')
    arrays=[]
    for name in CONDITIONS:
        array=np.load(SOURCE_FULL/(name+'.npy'),allow_pickle=False)
        if (array.shape!=(10,1204) or array.dtype!=np.dtype('<f8') or not np.isfinite(array).all()
                or metadata['cases'][name]['sha256']!=inventory[name+'.npy']['sha256']
                or metadata['cases'][name]['order_matches'] is not True):raise ValueError('Full source return changed')
        arrays.append(array)
    return names,np.stack(arrays)


def validate_source_values(source,summary,review,names,values,rates,volume):
    parent=read(ROOT/source['parent_V5_protocol']);strict=set(parent['criteria']['strict_source_inputs'])|set(source['PIK3C2A_strict_inputs'])
    if np.min(values[:,:,:1196])<-1e-9 or np.any(values[:,:,[names.index(n) for n in strict]]<0):
        raise ValueError('Registered source floor or actual-law input domain failed')
    factor=volume*1e-9;births=values[:,:,-8:]*factor
    if np.any(births<0) or np.any(np.diff(births,axis=1)<-1e-28):raise ValueError('Nonnegative independent gross-counter ledger required')
    for forms in [parent['SPRY2_pool']['forms'],source['PIK3C2A_source']['forms']]:
        if np.any(values[:,:,[names.index(n) for n in forms]].sum(axis=2)<0):raise ValueError('Source aggregate stock domain failed')
    if (summary.get('schema')!='four_gene_expression_result_v1' or summary['completed_conditions']!=list(CONDITIONS)
            or set(summary['conditions'])!=set(CONDITIONS) or summary.get('protocol_sha256')!=FIXED_PINS[SOURCE_PLAN]
            or any(summary.get(k) is not False for k in ['experimental_validation','metabolic_allocation_solved','source_cell_isoform_inferred'])):
        raise ValueError('Unchanged complete source result contract required')
    for index,name in enumerate(CONDITIONS):
        report=summary['conditions'][name]
        for r in [report['accepted_six_owner_assessment'],report['PIK3C2A']]:
            if r.get('passed') is not True or any(not math.isfinite(v) or not 0<=v<=1 for v in r['maximum_normalized_errors'].values()):
                raise ValueError('Every inherited and new source proof must pass')
        final=np.asarray(report['PIK3C2A']['final_birth_mol'])
        if final.shape!=(8,) or np.any(abs(births[index,-1]-final)>1e-40+1e-13*abs(final)):
            raise ValueError('Saved counter-coordinate to mol map changed')
    for key in ['full_state_convergence','parent_V5_comparisons']:
        for r in summary[key].values():
            for v in r.values():
                numbers=v.values() if isinstance(v,dict) else [v]
                if any(not math.isfinite(n) or not 0<=n<=1 for n in numbers):raise ValueError('Source convergence/parent comparison failed')
    if (review.get('passed') is not True or review.get('protocol_sha256')!=FIXED_PINS[SOURCE_PLAN]
            or review.get('summary_sha256')!=FIXED_PINS[SOURCE_SUMMARY] or review.get('exit_sha256')!=FIXED_PINS[SOURCE_EXIT]
            or review.get('rates_replayed')!=480 or review.get('all_counter_amounts_observed_nonnegative') is not True
            or any(not math.isfinite(v) or not 0<=v<=1 for v in review['maxima'].values())):
        raise ValueError('Independent accepted source replay required')
    verify_rate_hashes(rates,review['rate_reconstruction_SHA256_by_case'])
    ceiling=np.asarray([source['birth_rate_ceiling_mol_s'][n] for n in NAMES])
    if (ceiling.shape!=(8,) or not np.isfinite(ceiling).all() or np.any(ceiling<=0)
            or np.any(rates-ceiling>1e-30+1e-6*ceiling)
            or np.any(births-np.asarray(TIMES)[None,:,None]*ceiling>1e-26+1e-6*np.asarray(TIMES)[None,:,None]*ceiling)):
        raise ValueError('Registered source rate/integral ceilings failed')
    if np.any(rates[4:,:,4]!=0) or np.any(births[4:,:,4]!=0) or np.any(births[4:,-1,5]<=0):
        raise ValueError('SPRY2 TCoff must preserve independent protein continuation')
    return births,ceiling


def intake(plan):
    authenticate(plan);source=read(ROOT/SOURCE_PLAN);summary=read(ROOT/SOURCE_SUMMARY);review=read(ROOT/SOURCE_REVIEW)
    if source['events']!=EVENTS or source['times']!=list(TIMES) or [c['name'] for c in source['conditions']]!=list(CONDITIONS):
        raise ValueError('Exact eight source owners and six cases required')
    source_execution(source,summary,read(ROOT/SOURCE_LAUNCH),read(ROOT/SOURCE_EXIT))
    manifest=read(ROOT/'runs/four_gene_expression_v1/manifest.json')
    if (manifest['protocol_sha256']!=FIXED_PINS[SOURCE_PLAN] or manifest['input_sha256']!=source['input_sha256']
            or manifest['event_records']!=EVENTS):raise ValueError('Source manifest changed')
    names,values=source_arrays(source,summary);literal=load(ROOT/MATH_HELPER,'accepted_literal_birth_math')
    xml=(ROOT/SOURCE).read_text();model=_child(ET.fromstring(xml),'model')
    volume=float(next(c for c in _child(model,'listOfCompartments') if c.get('id')=='Cytoplasm').get('size'))
    rates=np.stack([replay_birth_rates(xml,names[:1196],a[:,:1196],case,literal.calculate)
        for a,case in zip(values,source['conditions'])])
    births,ceiling=validate_source_values(source,summary,review,names,values,rates,volume)
    references=accepted_references()
    if references!=plan['references'] or source['birth_rate_ceiling_mol_s']!=plan['birth_rate_ceiling_mol_s']:
        raise ValueError('Registered references or source ceiling vector changed')
    source_arrays(source,summary);authenticate(plan)
    return references,rates,births,ceiling


def journal_budget(columns,block_bytes=4096):
    if len(columns)!=2 or any(type(n) is not int or not 0<n<65536 for n in columns) or type(block_bytes) is not int or block_bytes<=0:
        raise ValueError('Two bounded common-operator column counts required')
    vectors=allocated=0
    for n in columns:
        header=io.BytesIO();np.lib.format.write_array_header_1_0(header,{'descr':'<f8','fortran_order':False,'shape':(n,)})
        length=len(header.getvalue())+8*n;vectors+=16*length
        allocated+=16*((length+block_bytes-1)//block_bytes)*block_bytes
    allocated+=METADATA_CAP+19*(block_bytes-1)+block_bytes
    total=max(vectors+METADATA_CAP,allocated)
    if total>JOURNAL_CAP:raise ValueError('Every returned endpoint will not fit private3MiB before LP')
    return {'vectors':vectors,'metadata':METADATA_CAP,'logical':vectors+METADATA_CAP,'allocated_upper':allocated,'total':total}


def private_inventory(prefix,cap=JOURNAL_CAP,*,source=False):
    prefix=Path(prefix)
    if prefix.is_symlink():raise ValueError('Private journal alias forbidden')
    if not prefix.exists():return {}
    st=prefix.stat()
    if not prefix.is_dir() or st.st_uid!=os.getuid() or st.st_mode&0o777!=0o700:raise ValueError('Owned private directory700 required')
    allowed={'species.json',*(n+'.npy' for n in CONDITIONS)} if source else {
        'manifest.json',*(c+'_audits.json' for c in CONTEXTS),
        *(f'{c}_{i}.json' for c in CONTEXTS for i in range(8)),
        *(f'{c}_{i}_{kind}.npy' for c in CONTEXTS for i in range(8) for kind in ['zero','peak'])}
    rows={}
    for p in prefix.iterdir():
        s=p.lstat()
        if (p.name not in allowed or p.is_symlink() or not p.is_file() or s.st_uid!=os.getuid()
                or s.st_mode&0o777!=0o600 or s.st_nlink!=1):raise ValueError('Private regular file600 identity required')
        rows[p.name]={'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'sha256':digest(p)}
    if max(st.st_size+sum(r['bytes'] for r in rows.values()),st.st_blocks*512+sum(r['allocated_bytes'] for r in rows.values()))>cap:
        raise ValueError('Private logical/allocated journal cap')
    return rows


def journal_usage(prefix):
    rows=private_inventory(prefix)
    if not Path(prefix).exists():return 0
    s=Path(prefix).stat()
    return max(s.st_size+sum(r['bytes'] for r in rows.values()),s.st_blocks*512+sum(r['allocated_bytes'] for r in rows.values()))


def safe_json(value):
    if isinstance(value,dict):return {k:safe_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe_json(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if math.isfinite(value) else str(float(value))
    if isinstance(value,np.generic):return value.item()
    return value


def private_write(prefix,name,body,*,metadata=False):
    rows=private_inventory(prefix);target=Path(prefix)/name
    if target.exists() or target.is_symlink():raise FileExistsError('Private returned artifact already exists')
    if metadata and len(body)+sum(r['bytes'] for n,r in rows.items() if n.endswith('.json'))>METADATA_CAP:
        raise ValueError('Private metadata64KiB cap')
    block=os.statvfs(prefix).f_frsize;st=Path(prefix).stat()
    if max(st.st_size+sum(r['bytes'] for r in rows.values())+len(body),
            st.st_blocks*512+block+sum(r['allocated_bytes'] for r in rows.values())+((len(body)+block-1)//block)*block)>JOURNAL_CAP:
        raise ValueError('Remaining journal cannot preserve returned artifact')
    with os.fdopen(os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:
        f.write(body);f.flush();os.fsync(f.fileno())
    return private_inventory(prefix)


def private_json(prefix,name,value):
    return private_write(prefix,name,(json.dumps(safe_json(value),separators=(',',':'),allow_nan=False)+'\n').encode(),metadata=True)


def save_endpoint(prefix,context,index,endpoint):
    """Preserve every exposed numeric return before caller quality/domain tests."""
    if context not in CONTEXTS or type(index) is not int or not 0<=index<8:raise ValueError('Registered context/owner required')
    observed={}
    for kind,key in [('zero','_zero_fluxes'),('peak','_capacity_fluxes')]:
        if key not in endpoint:continue
        array=np.asarray(endpoint[key])
        if array.dtype.kind not in 'biufc' or array.nbytes>JOURNAL_CAP:
            raise ValueError('Unsupported/oversize returned vector cannot be fully preserved under journal cap')
        stream=io.BytesIO();np.lib.format.write_array(stream,array,version=(1,0),allow_pickle=False)
        name=f'{context}_{index}_{kind}.npy';private_write(prefix,name,stream.getvalue())
        observed[kind]={'shape':list(array.shape),'dtype':str(array.dtype),'sha256':digest(Path(prefix)/name)}
    public={k:v for k,v in endpoint.items() if not k.startswith('_')}
    eliminated=public.get('exact_fixed_zero_elimination')
    if isinstance(eliminated,dict):
        public['exact_fixed_zero_elimination']={k:{'count':len(ids),
            'ordered_IDs_SHA256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()} for k,ids in eliminated.items()}
    private_json(prefix,f'{context}_{index}.json',{'endpoint':public,'observed_arrays':observed,
        'elimination_scope':'Ordered eliminated IDs are reconstructed from common bounds plus exact other-seven task/drain zeros.'})
    return private_inventory(prefix)


def validate_endpoint(endpoint,columns):
    capacity=endpoint.get('capacity')
    if (capacity is None or not math.isfinite(capacity) or capacity<=1e-7
            or endpoint.get('certificate_status')!='numerical_endpoint_certificate'):
        raise ValueError('Resolved positive achieved endpoint unavailable')
    for key in ['_zero_fluxes','_capacity_fluxes']:
        a=np.asarray(endpoint.get(key))
        if a.shape!=(columns,) or a.dtype!=np.dtype('<f8') or not np.isfinite(a).all():
            raise ValueError('Returned endpoint shape/dtype/domain failed after preservation')


def build_unions(models,references,build_rna_task,build_protein_task):
    unions={};audits={}
    for context in CONTEXTS:
        union=models.pop(context);audits[context]=[]
        for i,ref in enumerate(references):
            if ref['kind']=='RNA':
                union,audit=build_rna_task(union,ref['counts'],label='EIGHT_'+str(i),compartment='n')
                audit={'translation_reaction':audit['polymerization_reaction'],**audit}
            else:union,audit=build_protein_task(union,ref['counts'],label='EIGHT_'+str(i))
            audits[context].append({'event':ref['event'],**audit});gc.collect()
        unions[context]=union
    return unions,audits


def pure_endpoint(union,audits,index,scale,capacity):
    """Select one axis temporarily; the common operator/bounds are restored."""
    with union:
        for j,other in enumerate(audits):
            if j!=index:
                for key in ['translation_reaction','delivery_reaction']:
                    union.reactions.get_by_id(other[key]).bounds=(0,0)
        return capacity(union,audits[index],objective_scale=scale,compute_upper_bound=False)


def admissions(certificate,rates,ceiling):
    from vhcell.joint_resources import joint_flux_witness
    rates=np.asarray(rates,float);ceiling=np.asarray(ceiling,float)
    if (rates.shape!=(6,10,8) or ceiling.shape!=(8,) or not np.isfinite(rates).all()
            or not np.isfinite(ceiling).all() or np.any(rates<0) or np.any(ceiling<0)):
        raise ValueError('Six-by-ten eight-owner finite independent demands required')
    controls=[ceiling,np.zeros(8),*[np.eye(8)[i]*ceiling for i in range(8)],*rates.reshape(-1,8)]
    reports=[joint_flux_witness(certificate,q,include_fluxes=False) for q in controls]
    good=[r for r in reports if r['admitted']]
    return {'passed':len(good)==70,'witnesses':len(reports),
        'continuous_ceiling_weights':reports[0].get('endpoint_weights'),
        'maximum_weight_sum':max((r['sum_endpoint_weights'] for r in good),default=0.),
        'maximum_balance_residual':max((r['maximum_balance_residual'] for r in good),default=0.),
        'maximum_incremental_per_event':max((max(r['incremental_balance_per_event']) for r in good),default=0.),
        'first_failure':next(({'index':i,'report':r} for i,r in enumerate(reports) if not r['admitted']),None)}


def resources(plan,extra=0,*,prelaunch=False):
    authenticate(plan);controller=load(ROOT/'scripts/launch_four_gene_resources_v1.py','resource_budget_only')
    policy=read(ROOT/POLICY);code=sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
    visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    memory=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    private=journal_usage(JOURNAL);rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if rss>LIMITS['RSS_bytes']:raise ValueError('Worker RSS cap')
    forecast=controller.budget_forecast(policy,code=code+extra,project=visible+extra,free=free-extra,
        memory=memory,private=private,prelaunch=prelaunch)
    return {'code_bytes':code+extra,'project_bytes':visible+extra,'root_free_bytes':free-extra,
        'MemAvailable_bytes':memory,'private_bytes':private,'self_peak_RSS_bytes':rss,**forecast}


def write_project(path,value,plan):
    body=(json.dumps(safe_json(value),separators=(',',':'),allow_nan=False)+'\n').encode()
    cap={'manifest.json':8192,'summary.json':24576}.get(path.name)
    if cap is None or len(body)>cap:raise ValueError('Registered compact JSON cap')
    if str(path.relative_to(ROOT)) not in plan['phase_files']:raise ValueError('Output missing from complete phase')
    # Runtime resource guards stop work before every LP and after the job.
    # Their failure must not suppress the small failure receipt itself; the
    # whole phase allowance already reserves these output bytes externally.
    spent=sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
    if spent+len(body)>plan['maximum_code_bytes']:raise ValueError('Complete resource code phase cap')
    with path.open('xb') as f:f.write(body);f.flush();os.fsync(f.fileno())


def run(protocol,expected):
    plan=read(protocol);require_plan(plan)
    if digest(protocol)!=expected:raise ValueError('Frozen protocol digest changed')
    authenticate(plan);before=resources(plan,prelaunch=True)
    output=ROOT/plan['run_directory']
    if any(p.exists() or p.is_symlink() for p in [output,JOURNAL]):raise ValueError('Fresh once-only resource paths required')
    resource.setrlimit(resource.RLIMIT_CPU,(300,300));os.sched_setaffinity(0,{0});os.umask(0o077)
    output.mkdir();started=time.monotonic()
    result={'schema':'four_gene_resources_result_v1','passed':False,'failure':None,'protocol_sha256':expected,
        'contexts':{},'new_expression_calls':0,'metabolic_feedback':False,'experimental_validation':False,
        'source_cell_isoform_assigned':False,'exact_capacity_optimality_claimed':False}
    try:
        references,rates,births,ceiling=intake(plan)
        write_project(output/'manifest.json',{'protocol_sha256':expected,'input_sha256':plan['input_sha256'],
            'source_protocol_sha256':FIXED_PINS[SOURCE_PLAN],'source_summary_sha256':FIXED_PINS[SOURCE_SUMMARY],
            'source_review_sha256':FIXED_PINS[SOURCE_REVIEW],'resources_before':before,'request_definition':plan['request_definition']},plan)
        # These are the first metabolic model construction and LP imports in
        # this worker; they are unreachable through preparation/pure fixtures.
        from cobra.util.array import create_stoichiometric_matrix
        from vhcell.biosynthesis import build_protein_task,capacity_endpoints
        from vhcell.rna_biosynthesis import build_rna_task
        from vhcell.joint_resources import prepare_joint_certificate
        loader=load(ROOT/'scripts/run_pten_coupling.py','accepted_native_metabolic_contexts')
        models,medium=loader.load_models();unions,audits=build_unions(models,references,build_rna_task,build_protein_task);del models
        counts=[len(unions[c].reactions) for c in CONTEXTS]
        if counts!=COLUMNS:raise ValueError('Expected native-plus-eight-task reaction counts changed')
        budget=journal_budget(counts,os.statvfs(JOURNAL.parent).f_frsize)
        if os.getuid()!=1000 or JOURNAL.parent.is_symlink() or JOURNAL.parent.resolve()!=JOURNAL.parent:
            raise ValueError('Owned persistent journal parent required')
        JOURNAL.mkdir(mode=0o700)
        private_json(JOURNAL,'manifest.json',{'protocol_sha256':expected,'journal_budget':budget,
            'columns':dict(zip(CONTEXTS,COLUMNS)),'rows':dict(zip(CONTEXTS,ROWS)),
            'source_rate_grid_SHA256':read(ROOT/SOURCE_REVIEW)['rate_reconstruction_SHA256_by_case']})
        for c,context in enumerate(CONTEXTS):
            union=unions.pop(context);ids=[r.id for r in union.reactions]
            matrix=create_stoichiometric_matrix(union,array_type='lil').tocsr();matrix.sort_indices()
            bounds=np.asarray([r.bounds for r in union.reactions],dtype='<f8')
            if matrix.shape!=(ROWS[c],COLUMNS[c]):raise ValueError('Expected common operator shape changed')
            meta={'shape':list(matrix.shape),'audits':audits[context],
                'reaction_order_SHA256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                'metabolite_order_SHA256':hashlib.sha256(json.dumps([m.id for m in union.metabolites],separators=(',',':')).encode()).hexdigest(),
                'bounds_f64_SHA256':hashlib.sha256(bounds.tobytes()).hexdigest(),
                'CSR_SHA256':hashlib.sha256(matrix.data.astype('<f8').tobytes()+matrix.indices.astype('<u4').tobytes()+matrix.indptr.astype('<u4').tobytes()).hexdigest()}
            private_json(JOURNAL,context+'_audits.json',meta);endpoints=[]
            for index,(ref,audit) in enumerate(zip(references,audits[context])):
                resources(plan);print('Solving registered8-owner endpoint:',context,ref['event'],flush=True)
                endpoint=pure_endpoint(union,audits[context],index,objective_scale(ref),capacity_endpoints)
                save_endpoint(JOURNAL,context,index,endpoint)
                validate_endpoint(endpoint,len(ids))
                if ids!=[r.id for r in union.reactions] or not np.array_equal(bounds,np.asarray([r.bounds for r in union.reactions])):
                    raise ValueError('Pure-axis temporary bounds/order were not restored')
                endpoints.append(endpoint);gc.collect()
            certificate=prepare_joint_certificate(endpoints,matrix,bounds)
            report=admissions(certificate,np.asarray([[requests(row) for row in case] for case in rates]),requests(ceiling))
            result['contexts'][context]={'capacities':[e['capacity'] for e in endpoints],**report}
            if not report['passed']:raise ValueError('A registered eight-owner request is outside the joint primal certificate')
            del union;gc.collect()
        result.update(passed=True,references=references,cost_vectors=ledger(references,np.zeros(8))['per_event'],
            final_counter_ledgers=[{k:v for k,v in ledger(references,amounts).items() if k!='per_event'} for amounts in births[:,-1]],
            source_rate_grid_SHA256=read(ROOT/SOURCE_REVIEW)['rate_reconstruction_SHA256_by_case'])
    except Exception as error:result['failure']={'type':type(error).__name__,'message':str(error)}
    try:
        authenticate(plan)
        if digest(protocol)!=expected:raise ValueError('Final protocol changed')
        result['resources_after']=resources(plan);result['all_pins_unchanged_after']=True
    except Exception as error:result.update(passed=False,integrity_or_resource_failure=str(error))
    try:result['private_journal']={'path':str(JOURNAL),'inventory':private_inventory(JOURNAL)}
    except Exception as error:result.update(passed=False,private_inventory_failure=str(error))
    result.update(elapsed_seconds=time.monotonic()-started,
        preservation_scope='Every exposed returned endpoint array; internal arrays not returned by the unchanged endpoint helper are unavailable. No compressed/canonical basis duplicate.')
    write_project(output/'summary.json',result,plan)
    print(json.dumps({'passed':result['passed'],'failure':result['failure'],'summary_sha256':digest(output/'summary.json')}),flush=True)
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();raise SystemExit(run(args.run,args.sha256))
