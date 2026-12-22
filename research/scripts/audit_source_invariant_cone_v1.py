#!/usr/bin/env python3
"""A fixed coordinate-cone proof relative to the full source regular domain."""
import argparse
from collections import Counter
from fractions import Fraction as F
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
import time
import xml.etree.ElementTree as ET

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PHASE='source_invariant_cone_v1'
SOURCE='data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
POLICY='results/resource_budget_phase_v61.json'
ALLOCATION='results/resource_budget_phase_v60.json'
MEMBERS='models/source_invariant_cone_members_v1.json'
RESULT='results/source_invariant_cone_v1.json';RESULT_CAP=65536
PRIVATE=Path('/home/ubuntu/.cache/vhcell-analytic-source-binding-v1')
CASES=('EGF_1nM','EGF_1nM_tight')
ANCHORS=('constructor_C0','scales','solver_Q0','entry_C0')
LITERAL_HELPER='scripts/audit_source_positivity_v1.py'
INDEPENDENT_LITERAL_HELPER='code_history/review_source_positivity_saved_v1.py'
OLD_PROOF='results/source_positivity_audit_v1.json'
OLD_REVIEW='results/source_positivity_audit_saved_review_v1.json'
OLD_CLOSURE='results/source_positivity_audit_preservation_v1.json'
BOUND_RESULT='results/source_birth_bounds_v2.json'
BOUND_REVIEW='results/source_birth_bounds_saved_review_v2.json'
BOUND_CLOSURE='results/source_birth_bounds_preservation_v2.json'
ANALYTIC_PLAN='models/analytic_source_binding_v1.json'
ANALYTIC_SUMMARY='runs/analytic_source_binding_v1/summary.json'
ANALYTIC_REVIEW='results/analytic_source_binding_saved_review_v1.json'
ANALYTIC_CLOSURE='results/analytic_source_binding_preservation_v1.json'
MEMBER_ID_SHA='dfa51c907f5d4324644c9db2c8c0c0e0836db8423dca3c6c076e5c5db58a572b'
DOMAIN='Every original AST node defined and finite on D.'
LIMITS={'CPU_seconds':120,'whole_wall_seconds':150,'RSS_bytes':536870912,'prelaunch_MemAvailable_bytes':7516192768,
        'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
APPROVALS=('results/source_invariant_cone_root_review_v1.json','results/source_invariant_cone_prelaunch_review_v1.json')
AUTHOR_FILES=('scripts/audit_source_invariant_cone_v1.py','tests/test_source_invariant_cone_v1.py','docs/SOURCE_INVARIANT_CONE_V1_PLAN.md')
ROOT_PRODUCER='code_history/review_source_invariant_cone_root_v1.py'
SAVED_PRODUCER='code_history/review_source_invariant_cone_saved_v1.py'
PHASE_FILES=(*AUTHOR_FILES,MEMBERS,ROOT_PRODUCER,SAVED_PRODUCER,'results/source_invariant_cone_saved_review_v1.json',
    'models/source_invariant_cone_draft_v1.json','models/source_invariant_cone_v1.json',*APPROVALS,RESULT,
    'docs/SOURCE_INVARIANT_CONE_V1_RESULT.md','results/source_invariant_cone_preservation_v1.json')
FIXED_PINS={
    POLICY:'e536afc9b0be016381985670d227855fa295ab3af21ef2172b7c2fa484cdb759',
    ALLOCATION:'40246077e817f63c7c9b567953fc495d6f65034b9485f7ca8a77981183879a7e',
    SOURCE:'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    MEMBERS:'9fbfe3611a04f2f858e350c8232f0a710fe44af7a4a5d2a5c0945b6b28b28646',
    LITERAL_HELPER:'f6bc3c5a1bb6ecc5594d443145a2c5776b104571c7aca38d617edecc9e3f00f4',
    INDEPENDENT_LITERAL_HELPER:'1fac07d05f6d425c49fa198e1e0f3e81a757a62b9d2ae8ae32d9d5b13e51d18e',
    OLD_PROOF:'8c09e9949f2b826f7405f80d9b9fdffc3dbc06bfac683ebc03f47956a56b2de1',
    OLD_REVIEW:'6662462c7cea53e273867f04dee7c24f5f609d7cadfc25274dd82ffcd817104c',
    OLD_CLOSURE:'8155d775f12157257bd581b28458d7eef09a22974f9b1172ff95e5c326e05dae',
    BOUND_RESULT:'9e9a607c68e603842fded721e3d6c2d0e9c503eba57191a9c7ddf03a8b29e25b',
    BOUND_REVIEW:'9debff6ef160a6e6c1f47c3944f0424d9bdc600fb91a09966964d87616d0335e',
    BOUND_CLOSURE:'9acd04e162a01f1b179131bfd610a7cf589399494813cbd49b0536df5386dc0f',
    ANALYTIC_PLAN:'d80adde5bc1533fc62fb3c4ce9091cca42a275d490670f53f07927b35ff16975',
    ANALYTIC_SUMMARY:'0436cc88ab788a3b729690933a4d1c36418fb3bd34dde04768236d92eec32260',
    ANALYTIC_REVIEW:'af81e47d553a3fb6c4b955fa0073f78282da833b08af3f6a7a09cf63c9245495',
    ANALYTIC_CLOSURE:'c16f602b540bd4f40956f18058d7caa191b18e77be045164fc35fa278226cbd5'}
INPUTS=(*FIXED_PINS,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER)
NEG,ZERO,POS=1,2,4;UNKNOWN=7


def read(path):return json.loads(Path(path).read_text())
def encoded(value):return (json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
def contract_digest(value):return hashlib.sha256((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()).hexdigest()
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for chunk in iter(lambda:stream.read(65536),b''):h.update(chunk)
    return h.hexdigest()
def tag(node):return node.tag.rsplit('}',1)[-1]
def group(node,name):
    groups=[n for n in node if tag(n)==name]
    if len(groups)>1:raise ValueError('Repeated source list')
    return list(groups[0])if groups else[]
def need(condition,message):
    if not condition:raise ValueError(message)


def literal_parser():
    """Reuse only the held lexical parser, never the old sign audit/main."""
    path=ROOT/LITERAL_HELPER
    need(digest(path)==FIXED_PINS[LITERAL_HELPER],'Held literal parser changed')
    spec=importlib.util.spec_from_file_location('held_source_literal_parser',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def validate_members(members,ids,source_sha):
    indices=members.get('source_indices',[])
    need(members.get('schema')=='source_invariant_cone_members_v1'and members.get('candidate_only')is True
        and members.get('source_sha256')==source_sha and members.get('selected_species_count')==len(indices)
        and isinstance(indices,list)and indices and all(type(i)is int and 0<=i<len(ids)for i in indices)
        and indices==sorted(set(indices)),'Literal ordered candidate indices/source binding required')
    chosen=[ids[i]for i in indices]
    need('EIF4E'in chosen and contract_digest(chosen)==members.get('selected_id_order_sha256'),'Exact selected ID order and target required')
    return indices,chosen


def mask(value):return NEG if value<0 else POS if value>0 else ZERO
def add_signs(a,b):
    out=0
    for x in (NEG,ZERO,POS):
        for y in (NEG,ZERO,POS):
            if a&x and b&y:out|=y if x==ZERO else x if y==ZERO or x==y else UNKNOWN
    return out
def times_signs(a,b):
    out=0
    for x in (NEG,ZERO,POS):
        for y in (NEG,ZERO,POS):
            if a&x and b&y:out|=ZERO if ZERO in(x,y)else POS if x==y else NEG
    return out
def negative_sign(a):return(POS if a&NEG else 0)|(ZERO if a&ZERO else 0)|(NEG if a&POS else 0)


def fold(operator,values):
    if any(v is None for v in values):return None
    if operator=='plus':out=sum(values,F(0))
    elif operator=='minus':out=-values[0]if len(values)==1 else values[0]-values[1]
    elif operator=='times':
        out=F(1)
        for value in values:out*=value
    elif operator=='divide':
        if values[1]==0:return None
        out=values[0]/values[1]
    elif operator=='power':
        exponent=values[1]
        if exponent.denominator!=1 or not 1<=exponent<=64:return None
        if max(values[0].numerator.bit_length(),values[0].denominator.bit_length())*exponent>16384:
            raise ValueError('constant_expression_budget')
        out=values[0]**int(exponent)
    else:return None
    if max(out.numerator.bit_length(),out.denominator.bit_length())>16384:raise ValueError('constant_expression_budget')
    return out


def constant_value(tree,constants):
    operator=tree[0]
    if operator=='num':return F(tree[1])
    if operator=='ci':return constants.get(tree[1])
    if operator=='unsupported':return None
    return fold(operator,[constant_value(t,constants)for t in tree[1:]])


def grammar(tree,constants,species):
    """Every original subtree is checked before any relative-face pruning."""
    operator=tree[0];errors=set();predicates=[]
    if operator=='num':return predicates,errors
    if operator=='ci':
        if tree[1]not in constants and tree[1]not in species:errors.add('unknown_symbol')
        return predicates,errors
    if operator=='unsupported':return predicates,{'unsupported_operator'}
    if operator not in('plus','minus','times','divide','power'):return predicates,{'unsupported_operator'}
    if operator=='divide':predicates.append(['divide_denominator',contract_digest(tree[2])])
    for child in tree[1:]:
        p,e=grammar(child,constants,species);predicates.extend(p);errors.update(e)
    try:
        if operator=='divide'and constant_value(tree[2],constants)==0:errors.add('constant_zero_divisor')
        if operator=='power':
            exponent=constant_value(tree[2],constants)
            if exponent is None or exponent.denominator!=1 or not 1<=exponent<=64:errors.add('unsupported_power')
        constant_value(tree,constants)
    except ValueError as error:errors.add(str(error))
    return predicates,errors


def face_sign(tree,constants,selected,boundary):
    """Conditional on D: grammar errors cannot enter this evaluator.

    Original undefined expressions are not declared defined. At points in D,
    all factors are finite, so zero/even-power SIGN obligations can disappear.
    The original-domain predicate ledger is retained separately and unchanged.
    """
    operator=tree[0]
    if operator=='num':value=F(tree[1]);return mask(value),value,set()
    if operator=='ci':
        name=tree[1]
        if name==boundary:return ZERO,F(0),set()
        if name in constants:return mask(constants[name]),constants[name],set()
        return ZERO|POS if name in selected else UNKNOWN,None,set()
    children=[face_sign(t,constants,selected,boundary)for t in tree[1:]]
    values=[x[1]for x in children];errors=set().union(*(x[2]for x in children))
    if operator=='times'and any(v==0 for v in values):return ZERO,F(0),set()
    if operator=='divide'and values[0]==0:return ZERO,F(0),set()
    if operator=='minus'and len(tree)==3 and tree[1]==tree[2]:return ZERO,F(0),set()
    if operator=='power':
        exponent=int(constant_value(tree[2],constants))
        if exponent%2==0:
            # Any finite real base has a nonnegative even power. Its sign is
            # unrestricted; its original definedness still belongs to D.
            errors=set();result=ZERO|POS
        else:result=children[0][0]
    elif operator=='times':
        result=POS
        for child in children:result=times_signs(result,child[0])
    elif operator=='divide':
        if children[1][0]not in(NEG,POS):errors.add('denominator_sign_unproved');result=UNKNOWN
        else:result=times_signs(children[0][0],children[1][0])
    else:
        terms=[x[0]for x in children]
        if operator=='minus':terms=[negative_sign(terms[0])]if len(terms)==1 else[terms[0],negative_sign(terms[1])]
        result=ZERO
        for term in terms:result=add_signs(result,term)
    try:value=fold(operator,values)
    except ValueError as error:return UNKNOWN,None,errors|{str(error)}
    if value is not None:result=mask(value)
    return result,value,errors


def parse_source(xml,expected_sha):
    need(isinstance(xml,bytes)and len(xml)<=33554432 and hashlib.sha256(xml).hexdigest()==expected_sha,'Exact bounded original source bytes required')
    text=xml.decode('utf-8');need('<!DOCTYPE'not in text.upper()and'<!ENTITY'not in text.upper(),'No source DTD/entities')
    helper=literal_parser();document=ET.fromstring(text);models=[n for n in document if tag(n)=='model']
    need(len(models)==1,'One source model required');model=models[0];issues=set()
    namespace=document.tag[:-4]if tag(document)=='sbml'else''
    if not re.fullmatch(r'\{http://www\.sbml\.org/sbml/level(?:2/version[1-5]|3/version[12]/core)\}',namespace):issues.add('unsupported_SBML_namespace')
    if not namespace or helper.core_namespace_gap(model,namespace):issues.add('unsupported_core_namespace')
    allowed={'notes','annotation','listOfUnitDefinitions','listOfCompartments','listOfSpecies','listOfParameters','listOfReactions'}
    if any(tag(n)not in allowed for n in model):issues.add('unsupported_model_child')
    if model.get('conversionFactor')is not None:issues.add('unsupported_conversion_factor')
    parameters=group(model,'listOfParameters');compartments=group(model,'listOfCompartments')
    species=group(model,'listOfSpecies');reactions=group(model,'listOfReactions')
    ids=[n.get('id')for n in species];allids=[n.get('id')for n in (*parameters,*compartments,*species,*reactions)]
    need(all(allids)and len(set(allids))==len(allids),'Complete unique source identifiers required')
    constants={};volumes={};records=[]
    for kind,nodes,attribute in [('parameter',parameters,'value'),('compartment',compartments,'size')]:
        for node in nodes:
            try:
                value=helper.primitive(node.get(attribute))
                need(node.get('constant')in('true','1'),'unresolved_fixed_'+kind)
                if kind=='compartment':need(value>0,'unresolved_fixed_compartment');volumes[node.get('id')]=value
                constants[node.get('id')]=value;records.append([kind,node.get('id'),float(node.get(attribute))])
            except ValueError:issues.add('unresolved_fixed_'+kind)
    factors={}
    for node in species:
        name=node.get('id')
        if any(node.get(k)not in('false','0')for k in('constant','boundaryCondition','hasOnlySubstanceUnits')):
            issues.add('unsupported_species_mode')
        if node.get('conversionFactor')is not None:issues.add('unsupported_conversion_factor')
        if node.get('compartment')not in volumes:issues.add('unresolved_species_volume')
        else:factors[name]=1/volumes[node.get('compartment')]
    rows=[];writers={name:[]for name in ids};domain_rows=[]
    for index,reaction in enumerate(reactions):
        errors=set();net={};tree=('unsupported','missing_kinetic_law',())
        if reaction.get('fast')in('true','1'):errors.add('fast_reaction')
        for kind,direction in [('listOfReactants',-1),('listOfProducts',1)]:
            for reference in group(reaction,kind):
                name=reference.get('species')
                try:
                    need(name in writers and reference.get('constant')in('true','1')and all(tag(c)in('notes','annotation')for c in reference),'unresolved_stoichiometry')
                    coefficient=helper.primitive(reference.get('stoichiometry'));need(coefficient>=0,'unresolved_stoichiometry')
                    net[name]=net.get(name,F(0))+direction*coefficient
                except ValueError:errors.add('unresolved_stoichiometry')
        net={k:v for k,v in net.items()if v};laws=[n for n in reaction if tag(n)=='kineticLaw']
        if len(laws)!=1:errors.add('kinetic_law_count')
        else:
            law=laws[0]
            if group(law,'listOfLocalParameters')or group(law,'listOfParameters'):errors.add('local_parameters_or_shadows')
            try:
                maths=[n for n in law if tag(n)=='math'];need(len(maths)==1,'unsupported_MathML');tree=helper.parse_math(maths[0])
            except ValueError:errors.add('unsupported_MathML')
        predicates,grammar_errors=grammar(tree,constants,set(ids));errors.update(grammar_errors)
        row=[index,reaction.get('id'),contract_digest(tree),[[k,str(net[k])]for k in sorted(net)],predicates,sorted(errors)]
        rows.append(row);domain_rows.append([index,predicates])
        for name,coefficient in net.items():writers[name].append((index,reaction.get('id'),coefficient,tree))
    runtime={'parameter_count':len(parameters),'compartment_count':len(compartments),
        'ordered_runtime_constants_sha256':hashlib.sha256(json.dumps(records,separators=(',',':'),allow_nan=False).encode()).hexdigest(),'passed':not any(x.startswith('unresolved_fixed_')for x in issues)}
    return ids,constants,factors,rows,writers,issues,runtime,domain_rows


def certify_faces(xml,members,expected_source_sha256):
    ids,constants,factors,reactions,writers,global_issues,runtime,domain_rows=parse_source(xml,expected_source_sha256)
    indices,chosen=validate_members(members,ids,expected_source_sha256);selected=set(chosen)
    bad_grammar=[row[0]for row in reactions if row[-1]];grammar_ok=not bad_grammar and not global_issues
    rows=[];failed=[];reason_counts=Counter();examples=[]
    for index in indices:
        name=ids[index];errors=set();contributors=[];signs=ZERO
        if not grammar_ok:errors.add('original_grammar_unproved')
        else:
            for ri,rid,coefficient,tree in writers[name]:
                result,_,term_errors=face_sign(tree,constants,selected,name)
                signs=add_signs(signs,times_signs(mask(coefficient),result));errors.update(term_errors)
                contributors.append([ri,rid,str(coefficient),reactions[ri][2],result,sorted(term_errors)])
            if signs&NEG:errors.add('negative_face_sign'if signs==NEG else'ambiguous_face_sign')
        if name not in factors:errors.add('row_factor_unproved')
        good=not errors
        if not good:
            failed.append(index);reason_counts.update(errors)
            if len(examples)<12:examples.append({'source_index':index,'species':name,'mask':signs,'reasons':sorted(errors),'contributors':contributors[:3]})
        rows.append([index,name,str(factors[name])if name in factors else None,contributors,signs,sorted(errors),good])
    ledger={'reaction_rows':reactions,'face_rows':rows,'global_issues':sorted(global_issues),'member_indices':indices,'domain_hypothesis':DOMAIN}
    return {'schema':'source_invariant_cone_faces_v1','audit_completed':True,'structural_cone_proved':grammar_ok and not failed,
        'source_sha256':expected_source_sha256,'source_species_count':len(ids),'source_reaction_count':len(reactions),
        'selected_species_count':len(chosen),'selected_id_order_sha256':contract_digest(chosen),
        'source_id_order_sha256':contract_digest(ids),'global_issues':sorted(global_issues),'all_original_grammar_proved':grammar_ok,
        'grammar_unproved_reaction_indices':bad_grammar,'original_domain_predicate_count':sum(len(r[4])for r in reactions),
        'original_domain_ledger_sha256':contract_digest(domain_rows),'failed_face_indices':failed,
        'face_results':[[r[0],r[4],r[6]]for r in rows],'reason_counts':dict(sorted(reason_counts.items())),
        'representative_witnesses':examples,'canonical_proof_ledger_sha256':contract_digest(ledger),
        'runtime_constant_binding':runtime,'regular_source_continuation_required':True,'global_definedness_proved':False,
        'unselected_coordinates_arbitrary_real':True,'actual_entry_verified':False,'full_orthant_positivity_claimed':False,
        'domain_hypothesis':DOMAIN,'scope':'Relative selected-coordinate cone on the full original rational source regular domain D; no global existence, full orthant, rounded path, changed-control or physical-clock claim.'}


def verify_entry_pair(arrays,recorded,source_ids,selected_ids,expected):
    """Bind actual stored entry bits by ID; this function performs no I/O."""
    conditions=expected['conditions'];cases=[c['name']for c in conditions];events=expected['events'];counter_count=len(events)
    order=recorded['species'];native_count=len(source_ids);width=native_count+counter_count
    need(cases==list(CASES)and counter_count>0 and len(set(source_ids))==native_count
        and len(selected_ids)==len(set(selected_ids))and set(selected_ids)<=set(source_ids),'Explicit source/selected IDs and captured pair required')
    need(recorded['protocol_sha256']==expected['protocol_sha256']and recorded['input_sha256']==expected['input_sha256']
        and recorded['source_sha256']==expected['source_sha256']and recorded['events']==events and recorded['times']==expected['times']
        and set(recorded['cases'])==set(cases)and len(order)==width and len(set(order))==width
        and set(order[:native_count])==set(source_ids)
        and order[-counter_count:]==['cumulative_'+e['name']+'_birth_reference'for e in events],
        'Captured source protocol/order/counter provenance changed')
    need(set(arrays)==set(cases),'Exactly two captured case arrays required')
    positions=[order.index(name)for name in selected_ids];first=None;reports={}
    for case,condition in zip(cases,conditions):
        evidence=recorded['cases'][case];values=arrays[case]
        need(evidence['condition']==condition and evidence['reference_time']==0. and evidence['entry_level']=='original full Q0/D'
            and evidence['runtime_constants']==expected['runtime_constants'],'Captured source condition/getter/entry attestation changed')
        need(set(values)==set(ANCHORS),'Four actual entry fields required')
        for value in values.values():
            need(isinstance(value,np.ndarray)and value.dtype==np.dtype('<f8')and value.shape==(width,)and np.isfinite(value).all(),
                'Finite real binary64 actual full entry arrays required')
        raw,scales,q0,entry=(values[field]for field in ANCHORS)
        need(np.all(scales>0)and raw[-counter_count:].tobytes()==np.zeros(counter_count,dtype='<f8').tobytes(),
            'Positive captured scales and original zero counter entry required')
        with np.errstate(over='raise',divide='raise',invalid='raise'):
            need(q0.tobytes()==(raw*scales).tobytes()and entry.tobytes()==(q0/scales).tobytes(),
                'Actual C0 -> D*C0 -> Q0/D bit chain changed')
        if first is not None:need(all(values[k].tobytes()==first[k].tobytes()for k in ANCHORS),'Both captured cases must have identical actual anchor bits')
        selected=entry[positions]
        need(np.all(selected>=0),'Actual selected entry has a negative coordinate')
        reports[case]={'anchor_data_sha256':{field:hashlib.sha256(values[field].tobytes()).hexdigest()for field in ANCHORS},
            'selected_entry_data_sha256':hashlib.sha256(selected.tobytes()).hexdigest(),'all_selected_nonnegative':True,
            'selected_minimum':float(np.min(selected))}
        first=values
    return {'actual_entry_verified':True,'selected_species_count':len(selected_ids),
        'captured_species_order_sha256':contract_digest(order),'source_id_order_sha256':contract_digest(source_ids),
        'selected_id_order_sha256':contract_digest(selected_ids),'selected_native_positions_sha256':contract_digest(positions),
        'both_cases_all4anchors_bit_identical':True,'cases':reports,'actual_entry_reference_time':0.,
        'actual_entry_interpretation':'Captured original full Q0/D; never a dense-output t0 row.',
        'original_six_case_initializers_certified':False}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':262144,'result_path':RESULT,'maximum_result_bytes':RESULT_CAP,'limits':dict(LIMITS),
        'source_sha256':FIXED_PINS[SOURCE],'selected_species_count':951,'selected_id_order_sha256':MEMBER_ID_SHA,
        'source_species_count':1196,'source_reaction_count':2998,'new_private_bytes':0,'conditions':list(CASES),
        'regular_source_continuation_required':True,'full_orthant_positivity_claimed':False}
def require_plan(plan,frozen=True):
    need(not any(plan.get(k)!=v for k,v in profile_contract().items())and plan.get('status')in('DRAFT','FROZEN')
        and set(plan.get('input_sha256',{}))==set(INPUTS)and plan.get('phase_files')==list(PHASE_FILES)
        and re.fullmatch('[0-9a-f]{64}',str(plan.get('metadata_contract_sha256',''))),'Exact lazy14-file cone profile required')
    if frozen:need(plan['status']=='FROZEN'and set(plan.get('approval_sha256',{}))==set(APPROVALS),'Frozen root/peer approvals required')


def verify_map(pins):
    for name,sha in pins.items():
        path=ROOT/name
        need(not Path(name).is_absolute()and'..'not in Path(name).parts and not path.is_symlink()and path.is_file()
            and path.resolve().is_relative_to(ROOT)and digest(path)==sha,'Pinned public artifact changed: '+name)


def authenticate(plan):
    need(all(plan['input_sha256'].get(n)==h for n,h in FIXED_PINS.items()),'Fixed source/candidate/history pins required')
    verify_map(plan['input_sha256'])
    old=read(ROOT/OLD_PROOF);review=read(ROOT/OLD_REVIEW);closure=read(ROOT/OLD_CLOSURE)
    need(old.get('audit_completed')is True and old.get('passed')is False and review.get('passed')is True
        and old['proof']['source_sha256']==FIXED_PINS[SOURCE]
        and old['proof']['unproved_boundary_indices']==[1,44,48,57,67,75]
        and old['proof']['rate_domain_unproved_reaction_indices']==[401]
        and review['result_sha256']==closure['result_sha256']==FIXED_PINS[OLD_PROOF]
        and closure.get('sufficient_orthant_proof_passed')is False and closure.get('independent_replay_passed')is True,
        'Original incomplete full-orthant proof must remain failed and preserved')
    bound=read(ROOT/BOUND_RESULT);bound_review=read(ROOT/BOUND_REVIEW)
    analytic=read(ROOT/ANALYTIC_SUMMARY);analytic_review=read(ROOT/ANALYTIC_REVIEW)
    need(bound.get('passed')is True and bound_review.get('passed')is True
        and bound_review['result_sha256']==FIXED_PINS[BOUND_RESULT]and bound['input_sha256'][SOURCE]==FIXED_PINS[SOURCE]
        and analytic.get('passed')is True and analytic_review.get('passed')is True
        and analytic['protocol_sha256']==analytic_review['protocol_sha256']==FIXED_PINS[ANALYTIC_PLAN]
        and analytic_review['summary_sha256']==FIXED_PINS[ANALYTIC_SUMMARY],'Accepted binary source and captured pair required')
    # Authenticate artifact bytes without recursively activating archived DRAFT
    # maps. These accepted closures use two explicit, different entry formats.
    for name in(OLD_CLOSURE,BOUND_CLOSURE,ANALYTIC_CLOSURE):
        record=read(ROOT/name);need(record.get('preservation_passed')is True,'Accepted preserved parent required')
        if name==ANALYTIC_CLOSURE:
            need(record.get('source_comparison_passed')is True and record['independent_review_sha256']==FIXED_PINS[ANALYTIC_REVIEW],
                'Accepted captured-source comparison required')
        else:need(record.get('independent_replay_passed')is True,'Accepted parent independent replay required')
        entries=record['entries']
        rows=[(n,v['bytes'],v['sha256'])for n,v in entries.items()]if isinstance(entries,dict)else entries
        for path,size,sha in rows:
            verify_map({path:sha});need((ROOT/path).stat().st_size==size,'Retained parent byte count changed')
    for name,sha in plan.get('approval_sha256',{}).items():
        verify_map({name:sha});need(read(ROOT/name).get('passed')is True,'Passed cone approval required')


def private_names():
    fields=(*ANCHORS,'birth_rates','full_concentrations','native_setter_readback','point_full_derivatives',
        'point_inputs','point_reduced_derivatives','solver_coordinates','solver_times')
    return {case+'_'+field+'.npy'for case in CASES for field in fields}|{'metadata.json'}


def contracts():
    """Public candidate/provenance descriptors; no XML proof or private read."""
    verify_map(FIXED_PINS)
    members=read(ROOT/MEMBERS);indices=members['source_indices']
    need(members['schema']=='source_invariant_cone_members_v1'and members['candidate_only']is True
        and members['source_sha256']==FIXED_PINS[SOURCE]and members['selected_species_count']==951
        and len(indices)==951 and all(type(i)is int and 0<=i<1196 for i in indices)and indices==sorted(set(indices))
        and members['selected_id_order_sha256']==MEMBER_ID_SHA,'Exact literal diagnostic candidate required')
    analytic=read(ROOT/ANALYTIC_PLAN);summary=read(ROOT/ANALYTIC_SUMMARY);bound=read(ROOT/BOUND_RESULT)
    journal=summary['private_journal'];conditions=analytic['conditions'];runtime=bound['runtime_constant_binding']
    need(runtime=={'parameter_count':3484,'compartment_count':4,'ordered_runtime_constants_sha256':'9d12dd508eec1898a0e7ad712487fdecd54ea08bd5c6d0f63578aeaaa1672bab','passed':True},
        'Accepted full binary parameter/volume getter binding required')
    need(journal['path']==str(PRIVATE)and set(journal['inventory'])==private_names()
        and journal['inventory']==bound['private_inventory']and bound['captured_private_path']==str(PRIVATE),
        'Exact unchanged 25-file captured journal required')
    need([c['name']for c in conditions]==list(CASES)and[c['rtol']for c in conditions]==[1e-7,1e-9]
        and all(c['EGF_initial_nM']==1 and c['transcription_off']is False for c in conditions)and len(analytic['events'])==8,
        'Only the two captured default-source EGF cases are eligible')
    expected={'protocol_sha256':FIXED_PINS[ANALYTIC_PLAN],'input_sha256':analytic['input_sha256'],
        'source_sha256':FIXED_PINS[SOURCE],'events':analytic['events'],'times':analytic['times'],
        'conditions':conditions,'runtime_constants':runtime}
    return {'schema':'source_invariant_cone_metadata_v1','source_sha256':FIXED_PINS[SOURCE],
        'candidate_sha256':FIXED_PINS[MEMBERS],'members':members,'expected_capture':expected,
        'private_journal':journal,'expected_native_count':1196,'expected_counter_count':8,
        'original_full_orthant_proof_passed':False,'allocation_policy_sha256':FIXED_PINS[ALLOCATION],
        'source_or_private_proof_activated':False}


def authenticate_private(prefix,expected):
    prefix=Path(prefix);status=prefix.lstat()
    need(not prefix.is_symlink()and prefix.resolve()==prefix and stat.S_ISDIR(status.st_mode)
        and status.st_uid==os.getuid()and stat.S_IMODE(status.st_mode)==0o700 and set(expected)==private_names(),
        'Exact existing owned0700 25-file journal required')
    found={}
    for path in prefix.iterdir():
        s=path.lstat()
        need(path.name in expected and not path.is_symlink()and stat.S_ISREG(s.st_mode)and s.st_nlink==1
            and s.st_uid==os.getuid()and stat.S_IMODE(s.st_mode)==0o600,'Existing owned single-link0600 retained file required')
        found[path.name]={'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'sha256':digest(path)}
    need(found==expected,'Complete retained private bytes/modes/names changed')
    return found


def read_entries(metadata,source_ids,selected_ids):
    # The caller authenticates every25 files before metadata or NPY parsing.
    recorded=read(PRIVATE/'metadata.json')
    arrays={case:{field:np.load(PRIVATE/(case+'_'+field+'.npy'),allow_pickle=False)for field in ANCHORS}for case in CASES}
    return verify_entry_pair(arrays,recorded,source_ids,selected_ids,metadata['expected_capture'])


def audit_inputs(plan):
    metadata=contracts();need(contract_digest(metadata)==plan['metadata_contract_sha256'],'Frozen public descriptors changed')
    xml=(ROOT/SOURCE).read_bytes();proof=certify_faces(xml,metadata['members'],FIXED_PINS[SOURCE])
    need(proof['source_species_count']==1196 and proof['source_reaction_count']==2998 and proof['selected_species_count']==951
        and proof['selected_id_order_sha256']==MEMBER_ID_SHA and proof['runtime_constant_binding']==metadata['expected_capture']['runtime_constants'],
        'Exact source/order/primitive contract required')
    model=next(n for n in ET.fromstring(xml)if tag(n)=='model');source_ids=[n.get('id')for n in group(model,'listOfSpecies')]
    selected_ids=[source_ids[i]for i in metadata['members']['source_indices']]
    before=authenticate_private(PRIVATE,metadata['private_journal']['inventory']);entry_error=None
    try:entry=read_entries(metadata,source_ids,selected_ids)
    except Exception as error:
        entry_error={'type':type(error).__name__,'message':str(error)};entry={'actual_entry_verified':False,'failure':entry_error}
    # A failed entry gate does not suppress the final whole-journal byte check.
    after=authenticate_private(PRIVATE,metadata['private_journal']['inventory'])
    need(before==after,'Retained private inventory changed during entry proof')
    if entry['actual_entry_verified']:
        need(entry['selected_id_order_sha256']==proof['selected_id_order_sha256']and entry['source_id_order_sha256']==proof['source_id_order_sha256'],
            'Proof/actual-entry identifier binding changed')
    passed=proof['structural_cone_proved']and entry['actual_entry_verified']
    return {'audit_completed':True,'passed':passed,'proof':proof,'entry_verification':entry,
        'EIF4E_assumption_discharged_under_regular_continuation':passed,'regular_source_continuation_required':True,
        'full_orthant_positivity_claimed':False,'original_orthant_audit_still_failed':True,'entry_failure':entry_error,
        'all25_private_files_unchanged_before_after':True,'private_inventory_sha256':contract_digest(after),
        'anchor_read_files':[case+'_'+field+'.npy'for case in CASES for field in ANCHORS],
        'metadata_file':'metadata.json','new_private_bytes':0,'original_six_case_initializers_certified':False,
        'scope':'Captured analytic EGF pair only. Selected-coordinate invariance on the full original source regular domain; no global existence/pole avoidance/full orthant/rounded path/physical clock/changed-control claim.'}


def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY);cap=policy['open_phases'][PHASE]['maximum_complete_project_bytes']
    code=sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())+extra
    project=sum(p.stat().st_size for p in ROOT.rglob('*')if p.is_file())+extra;free=shutil.disk_usage(ROOT).free-extra
    future=cap-code+sum(v['remaining_bytes']for n,v in policy['open_phases'].items()if n!=PHASE)+policy['reserved_future_output_bytes']
    private=sum(policy.get('new_private_caches',{}).values());usage=resource.getrusage(resource.RUSAGE_SELF)
    memory=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:'))
    need(cap==plan['maximum_code_bytes']and code<=cap and project+future<policy['maximum_project_path_visible_bytes']
        and free-future-private>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes'if prelaunch else'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024<=LIMITS['RSS_bytes']and usage.ru_utime+usage.ru_stime<=LIMITS['CPU_seconds'],
        'Complete cone/global CPU/RSS/free/memory reserve')
    return {'complete_phase_bytes_plus_pending':code,'project_bytes_plus_pending':project,'remaining_project_bytes':future,
        'reserved_other_future_private_bytes':private,'free_bytes_after_pending':free,'MemAvailable_bytes':memory,
        'CPU_seconds':usage.ru_utime+usage.ru_stime,'peak_RSS_bytes':usage.ru_maxrss*1024}


def run(protocol,expected):
    plan=read(protocol);require_plan(plan);authenticate(plan)
    need(digest(protocol)==expected,'Frozen cone protocol changed');output=ROOT/RESULT
    if output.exists()or output.is_symlink():raise FileExistsError('Fresh cone result required')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    before=resources(plan,prelaunch=True);started=time.monotonic()
    result={'schema':'source_invariant_cone_result_v1','audit_completed':False,'passed':False,'failure':None,
        'protocol_sha256':expected,'metadata_contract_sha256':plan['metadata_contract_sha256'],
        'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],'resources_before':before,
        'native_RHS_rate_ODE_LP_HTTP_constructor_calls':0,'new_private_bytes':0}
    try:
        result.update(audit_inputs(plan));authenticate(plan);need(digest(protocol)==expected,'Protocol changed after cone audit')
        result['all_public_pins_unchanged_after']=True;result['elapsed_seconds']=time.monotonic()-started
        result['resources_after']=resources(plan,extra=len(encoded(result)))
    except Exception as error:result.update(passed=False,failure={'type':type(error).__name__,'message':str(error)})
    payload=encoded(result)
    if len(payload)>RESULT_CAP:
        result={k:result[k]for k in('schema','protocol_sha256','metadata_contract_sha256','input_sha256','approval_sha256')}
        result.update(passed=False,audit_completed=False,failure={'type':'ResultCapError','message':'Candidate exceeded registered cone result cap.'},
            unretained_candidate_bytes=len(payload),unretained_candidate_sha256=hashlib.sha256(payload).hexdigest());payload=encoded(result)
    spent=sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())
    need(len(payload)<=RESULT_CAP and spent+len(payload)<=plan['maximum_code_bytes'],'Hard cone result/complete cap')
    with os.fdopen(os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb')as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'passed':result['passed'],'audit_completed':result['audit_completed'],'sha256':digest(output),'bytes':len(payload)}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    arguments=parser.parse_args();raise SystemExit(run(arguments.run,arguments.sha256))
