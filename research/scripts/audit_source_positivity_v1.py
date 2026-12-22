#!/usr/bin/env python3
"""Narrow exact source-sign proof, without evaluating a kinetic rate or ODE."""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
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

ROOT=Path(__file__).resolve().parents[1]
PHASE='source_positivity_audit_v1'
SOURCE='data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
POLICY='results/resource_budget_phase_v59.json'
BOUND_RESULT='results/source_birth_bounds_v2.json'
BOUND_REVIEW='results/source_birth_bounds_saved_review_v2.json'
BOUND_CLOSURE='results/source_birth_bounds_preservation_v2.json'
COUNT_EVIDENCE='runs/signaling_baseline/summary.json'
RESULT='results/source_positivity_audit_v1.json';RESULT_CAP=32768
COEFFICIENT_CONVENTION='Exact real primitives Fraction.from_float(float(XML text)); sums/products/ratios thereafter exact.'
LIMITS={'CPU_seconds':60,'whole_wall_seconds':75,'RSS_bytes':536870912,'prelaunch_MemAvailable_bytes':7516192768,
        'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
APPROVALS=('results/source_positivity_audit_root_review_v1.json','results/source_positivity_audit_prelaunch_review_v1.json')
AUTHOR_FILES=('scripts/audit_source_positivity_v1.py','tests/test_source_positivity_v1.py','docs/SOURCE_POSITIVITY_AUDIT_V1_PLAN.md')
ROOT_PRODUCER='code_history/review_source_positivity_root_v1.py'
SAVED_PRODUCER='code_history/review_source_positivity_saved_v1.py'
PHASE_FILES=(*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,'results/source_positivity_audit_saved_review_v1.json',
    'models/source_positivity_audit_draft_v1.json','models/source_positivity_audit_v1.json',*APPROVALS,RESULT,
    'docs/SOURCE_POSITIVITY_AUDIT_V1_RESULT.md','results/source_positivity_audit_preservation_v1.json')
FIXED_PINS={POLICY:'ba9dbc8b316da62ca0c15c3f0dbf34fe2c0c5305b0776c3bf64a498fad55db11',
    SOURCE:'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    BOUND_RESULT:'9e9a607c68e603842fded721e3d6c2d0e9c503eba57191a9c7ddf03a8b29e25b',
    BOUND_REVIEW:'9debff6ef160a6e6c1f47c3944f0424d9bdc600fb91a09966964d87616d0335e',
    BOUND_CLOSURE:'9acd04e162a01f1b179131bfd610a7cf589399494813cbd49b0536df5386dc0f',
    COUNT_EVIDENCE:'4227fae6aad417eab4d7347257f8d15a6f6609c6092e2b124dbba01fd255d2a0'}
INPUTS=(*FIXED_PINS,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER)
NEG,ZERO,POS=1,2,4;UNKNOWN=NEG|ZERO|POS
DECIMAL=re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')


def read(path):return json.loads(Path(path).read_text())
def encoded(value):return (json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
def contract_digest(value):return hashlib.sha256((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()).hexdigest()
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(65536),b''):h.update(block)
    return h.hexdigest()
def tag(node):return node.tag.rsplit('}',1)[-1]
def children(node,name):return [x for x in node if tag(x)==name]
def group(node,name):
    matches=children(node,name)
    if len(matches)>1:raise ValueError('Repeated SBML list: '+name)
    return list(matches[0])if matches else[]
def primitive(text):
    if not isinstance(text,str)or not DECIMAL.fullmatch(text.strip()):raise ValueError('Finite decimal primitive required')
    binary=float(text)
    if not math.isfinite(binary):raise ValueError('Nonfinite source primitive')
    return F.from_float(binary)
def sign(value):return NEG if value<0 else POS if value>0 else ZERO
def info(mask=UNKNOWN,domain=False,value=None,reasons=()):return (mask,domain,value,frozenset(reasons))
def number(value):return info(sign(value),True,value)


def parse_math(node):
    """Literal narrow AST; unsupported syntax is a proof gap, never eval()."""
    if not node.tag.startswith('{http://www.w3.org/1998/Math/MathML}'):
        raise ValueError('Literal MathML namespace required')
    name=tag(node)
    if name=='math':
        if len(node)!=1:raise ValueError('One MathML expression required')
        return parse_math(node[0])
    if name=='ci'and not len(node):return ('ci',(node.text or'').strip())
    if name=='cn':
        if not len(node):return ('num',str(primitive((node.text or'').strip())))
        if(node.get('type')=='e-notation'and len(node)==1 and node[0].tag=='{http://www.w3.org/1998/Math/MathML}sep'
                and not len(node[0])and not(node[0].text or'').strip()):
            exponent=(node[0].tail or'').strip()
            if not re.fullmatch('[+-]?[0-9]+',exponent):raise ValueError('Literal decimal exponent required')
            return ('num',str(primitive((node.text or'').strip()+'e'+exponent)))
        raise ValueError('Unsupported numeric MathML')
    if name=='apply'and len(node)>=2:
        if len(node[0])or(node[0].text or'').strip()or not node[0].tag.startswith('{http://www.w3.org/1998/Math/MathML}'):
            raise ValueError('Literal empty MathML operator required')
        op=tag(node[0]);args=tuple(parse_math(n)for n in node[1:])
        if op not in ('plus','minus','times','divide','power'):return ('unsupported',op,args)
        if (op in ('minus','divide','power')and len(args)not in ((1,2)if op=='minus'else(2,))):
            raise ValueError('Unsupported operator arity')
        return (op,*args)
    return ('unsupported',name,())


def abstract(tree,environment,boundary=None):
    """Sign sets plus an independent defined/local-Lipschitz-domain proof.

    Domain errors survive zero products. No cancellation or factorization is
    guessed from samples. Only identical subtrees and exact constants cancel.
    """
    op=tree[0]
    if op=='num':return number(F(tree[1]))
    if op=='ci':return number(F(0))if tree[1]==boundary else environment.get(tree[1],info(reasons=('unknown_symbol',)))
    if op=='unsupported':return info(reasons=('unsupported_operator',))
    args=[abstract(t,environment,boundary)for t in tree[1:]]
    domain=all(a[1]for a in args);reasons=set().union(*(a[3]for a in args))
    values=[a[2]for a in args]
    mask=UNKNOWN;value=None
    if op=='power':
        exponent=values[1]
        if exponent is None or exponent.denominator!=1 or not 0<=exponent<=64:
            return info(reasons=reasons|{'unsupported_power'})
        power=int(exponent)
        if power==0 and args[0][0]&ZERO:
            return info(reasons=reasons|{'zero_power_domain'})
        mask=POS if power==0 else args[0][0]if power%2 else (ZERO if args[0][0]==ZERO else POS|(ZERO if args[0][0]&ZERO else 0))
        if values[0]is not None:value=values[0]**power
    elif op=='divide':
        if args[1][0]not in (NEG,POS):
            domain=False;reasons.add('denominator_not_strict')
        if values[1]==0:reasons.add('zero_denominator');domain=False
        if args[1][0]in(NEG,POS):mask=_multiply(args[0][0],args[1][0])
        if all(v is not None for v in values)and values[1]!=0:value=values[0]/values[1]
    elif op=='times':
        mask=POS
        for a in args:mask=_multiply(mask,a[0])
        if all(v is not None for v in values):
            value=F(1)
            for v in values:value*=v
    else:
        masks=[a[0]for a in args]
        if op=='minus':
            masks=[_negate(masks[0])]if len(args)==1 else[masks[0],_negate(masks[1])]
            if len(args)==2 and tree[1]==tree[2]:value=F(0)
        mask=ZERO
        for m in masks:mask=_add(mask,m)
        if all(v is not None for v in values):
            value=sum(values,F(0))if op=='plus'else-values[0]if len(values)==1 else values[0]-values[1]
    if value is not None:
        if max(value.numerator.bit_length(),value.denominator.bit_length())>16384:
            return info(reasons=reasons|{'constant_expression_budget'})
        mask=sign(value)
    return info(mask,domain,value,reasons)


def _negate(mask):return (POS if mask&NEG else 0)|(ZERO if mask&ZERO else 0)|(NEG if mask&POS else 0)
def _multiply(left,right):
    out=0
    for a in (NEG,ZERO,POS):
        for b in (NEG,ZERO,POS):
            if left&a and right&b:out|=ZERO if ZERO in(a,b)else POS if a==b else NEG
    return out
def _add(left,right):
    out=0
    for a in (NEG,ZERO,POS):
        for b in (NEG,ZERO,POS):
            if left&a and right&b:out|=b if a==ZERO else a if b==ZERO or a==b else UNKNOWN
    return out


def core_namespace_gap(node,namespace):
    """Opaque notes/annotations and separately checked MathML are not core."""
    if node.tag in(namespace+'notes',namespace+'annotation','{http://www.w3.org/1998/Math/MathML}math'):return False
    return not node.tag.startswith(namespace)or any(core_namespace_gap(n,namespace)for n in node)


def prove_orthant(xml,expected_source_sha256,coefficient_convention):
    if (not isinstance(xml,bytes)or len(xml)>33554432 or hashlib.sha256(xml).hexdigest()!=expected_source_sha256
            or coefficient_convention!=COEFFICIENT_CONVENTION):raise ValueError('Exact source bytes and binary primitive convention required')
    text=xml.decode('utf-8')
    if '<!DOCTYPE'in text.upper()or'<!ENTITY'in text.upper():raise ValueError('DTD/entities outside the source proof subset')
    document=ET.fromstring(text);models=children(document,'model')
    if len(models)!=1:raise ValueError('One literal SBML model required')
    model=models[0];issues=set();environment={};records=[];negative=[];nominal_bad=[];binary_bad=[]
    if document.get('level')not in('2','3'):issues.add('unsupported_SBML_level')
    namespace=document.tag[:-4]if tag(document)=='sbml'else''
    if not re.fullmatch(r'\{http://www\.sbml\.org/sbml/level(?:2/version[1-5]|3/version[12]/core)\}',namespace):
        issues.add('unsupported_SBML_namespace')
    if not namespace or core_namespace_gap(model,namespace):issues.add('unsupported_core_namespace')
    for name in ('listOfRules','listOfEvents','listOfInitialAssignments','listOfFunctionDefinitions','listOfConstraints'):
        if group(model,name):issues.add('unsupported_'+name)
    allowed={'notes','annotation','listOfUnitDefinitions','listOfCompartments','listOfSpecies','listOfParameters','listOfReactions',
        'listOfRules','listOfEvents','listOfInitialAssignments','listOfFunctionDefinitions','listOfConstraints'}
    if any(tag(n)not in allowed for n in model):issues.add('unsupported_model_child')
    for definition in group(model,'listOfUnitDefinitions'):
        for unit in group(definition,'listOfUnits'):
            try:
                if primitive(unit.get('multiplier','1'))<=0:issues.add('nonpositive_unit_multiplier')
            except ValueError:issues.add('unresolved_unit_multiplier')
    parameters=group(model,'listOfParameters');compartments=group(model,'listOfCompartments')
    species=group(model,'listOfSpecies');reactions=group(model,'listOfReactions')
    all_ids=[n.get('id')for n in (*parameters,*compartments,*species,*reactions)]
    if any(not n for n in all_ids)or len(set(all_ids))!=len(all_ids):raise ValueError('Unique complete source identifiers required')
    volumes={};nominal_volumes={}
    for kind,nodes,attribute in [('parameter',parameters,'value'),('compartment',compartments,'size')]:
        for node in nodes:
            name=node.get('id')
            try:
                value=primitive(node.get(attribute));records.append([kind,name,float(node.get(attribute))])
                if node.get('constant')not in('true','1'):raise ValueError('Explicit fixed primitive required')
                environment[name]=number(value)
                if kind=='parameter'and value<0:negative.append(name)
                if kind=='compartment':
                    if value<=0:raise ValueError('Strictly positive fixed volume required')
                    volumes[name]=value;nominal_volumes[name]=F(node.get(attribute))
            except ValueError:
                issues.add('unresolved_fixed_'+kind);environment[name]=info(reasons=('unresolved_fixed_'+kind,))
    species_by_id={n.get('id'):n for n in species};dynamic=[];row_factors={};initial_records=[];boundary_count=constant_count=0
    for index,node in enumerate(species):
        name=node.get('id');compartment=node.get('compartment');local=set();factor=None
        flags=[node.get(k)for k in ('constant','boundaryCondition','hasOnlySubstanceUnits')]
        if any(v not in('true','false','1','0')for v in flags):local.add('unresolved_species_mode')
        constant=flags[0]in('true','1');boundary=flags[1]in('true','1');amount=flags[2]in('true','1')
        constant_count+=constant;boundary_count+=boundary
        if compartment not in volumes:local.add('unresolved_species_volume')
        else:factor=F(1)if amount else 1/volumes[compartment]
        conversion=node.get('conversionFactor',model.get('conversionFactor'))
        if conversion is not None:
            c=environment.get(conversion,info())
            if conversion not in {p.get('id')for p in parameters}or not c[1]or c[2]is None or c[2]<=0:local.add('unresolved_positive_conversion')
            elif factor is not None:factor*=c[2]
        initial_fields=[k for k in ('initialConcentration','initialAmount')if node.get(k)is not None]
        initial=None;nominal=None
        try:
            if len(initial_fields)!=1 or compartment not in volumes:raise ValueError('One defined initial quantity required')
            key=initial_fields[0];raw=node.get(key);initial=primitive(raw);nominal=F(raw)
            if key=='initialAmount'and not amount:initial/=volumes[compartment];nominal/=nominal_volumes[compartment]
            if key=='initialConcentration'and amount:initial*=volumes[compartment];nominal*=nominal_volumes[compartment]
        except ValueError:local.add('unresolved_initial_quantity')
        if initial is None or initial<0:binary_bad.append(index)
        if nominal is None or nominal<0:nominal_bad.append(index)
        initial_records.append([index,name,None if nominal is None else str(nominal),None if initial is None else str(initial),sorted(local)])
        if constant or boundary:
            environment[name]=number(initial)if initial is not None and not local else info(reasons=local|{'unresolved_fixed_species'})
            if initial is None or initial<0:issues.add('negative_or_unresolved_fixed_species')
        else:
            dynamic.append(index);environment[name]=info(ZERO|POS,not local,None,local)
        row_factors[name]=(factor,local)
    reaction_rows=[];writers={n.get('id'):[]for n in species};domain_bad=[];stoich_bad=[];zero_net=0
    for index,reaction in enumerate(reactions):
        local=set();net={};name=reaction.get('id')
        if reaction.get('fast')in('true','1'):local.add('fast_reaction')
        for kind,direction in [('listOfReactants',-1),('listOfProducts',1)]:
            for reference in group(reaction,kind):
                sid=reference.get('species')
                try:
                    if (sid not in species_by_id or reference.get('constant')not in('true','1')
                            or any(tag(c)not in('notes','annotation')for c in reference)):
                        raise ValueError('Literal fixed species reference required')
                    coefficient=primitive(reference.get('stoichiometry'))
                    if coefficient<0:raise ValueError('Nonnegative source stoichiometry required')
                    net[sid]=net.get(sid,F(0))+direction*coefficient
                except ValueError:local.add('unresolved_stoichiometry')
        if 'unresolved_stoichiometry'in local:stoich_bad.append(index)
        zero_net+=sum(v==0 for v in net.values());net={k:v for k,v in net.items()if v}
        laws=children(reaction,'kineticLaw');tree=('unsupported','missing_kinetic_law',())
        if len(laws)!=1:local.add('kinetic_law_count')
        else:
            law=laws[0]
            if group(law,'listOfLocalParameters')or group(law,'listOfParameters'):local.add('local_parameters_or_shadows')
            try:
                maths=children(law,'math')
                if len(maths)!=1:raise ValueError('One kinetic MathML required')
                tree=parse_math(maths[0])
            except ValueError:local.add('unsupported_MathML')
        general=abstract(tree,environment)
        domain=general[1]and not local
        reasons=set(general[3])|local
        if not domain:domain_bad.append(index)
        row=[index,name,contract_digest(tree),[[sid,str(net[sid])]for sid in sorted(net)],general[0],domain,sorted(reasons)]
        reaction_rows.append(row)
        # An unresolved reference can hide a writer to any row. Do not silently
        # restrict that error to the partial net map we managed to decode.
        if 'unresolved_stoichiometry'in local:issues.add('unresolved_stoichiometry')
        for sid,coefficient in net.items():writers[sid].append((index,name,coefficient,tree,domain,reasons))
    ledger=[];proven=[];unproved=[];counts=Counter();examples=[]
    for index in dynamic:
        name=species[index].get('id');factor,local=row_factors[name];mask=ZERO;reasons=set(local);contributions=[]
        if issues:reasons.add('global_model_unproved')
        for ri,rid,coefficient,tree,domain,rate_reasons in writers[name]:
            boundary=abstract(tree,environment,name)
            contribution=_multiply(sign(coefficient),boundary[0]);mask=_add(mask,contribution)
            rate_issues=set(rate_reasons)|set(boundary[3])
            if not domain or not boundary[1]:rate_issues.add('rate_domain_unproved')
            reasons.update(rate_issues)
            contributions.append([ri,rid,str(coefficient),reaction_rows[ri][2],domain,boundary[0],sorted(rate_issues)])
        if factor is None or factor<=0:reasons.add('row_factor_unproved')
        if mask&NEG:reasons.add('negative_boundary'if mask==NEG else'ambiguous_boundary_sign')
        good=not reasons and not(mask&NEG)
        (proven if good else unproved).append(index)
        for reason in reasons:counts[reason]+=1
        if not good and len(examples)<24:examples.append({'species_index':index,'species':name,'row_sign_mask':mask,'reasons':sorted(reasons),
            'contributors':contributions[:4],'additional_contributors':max(0,len(contributions)-4)})
        ledger.append([index,name,None if factor is None else str(factor),contributions,mask,sorted(reasons),good])
    structural=not issues and not domain_bad and not stoich_bad and not unproved
    runtime={'parameter_count':len(parameters),'compartment_count':len(compartments),
        'ordered_runtime_constants_sha256':hashlib.sha256(json.dumps(records,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        'passed':not any(x.startswith('unresolved_fixed_')for x in issues)}
    proof_ledger={'reaction_rows':reaction_rows,'species_rows':ledger,'initial_rows':initial_records,'global_issues':sorted(issues)}
    return {'schema':'source_orthant_proof_v1','audit_completed':True,'passed':structural and not nominal_bad and not binary_bad,
        'source_sha256':expected_source_sha256,'primitive_interpretation':COEFFICIENT_CONVENTION,
        'dynamic_species_count':len(dynamic),'boundary_species_count':boundary_count,'constant_species_count':constant_count,
        'reaction_count':len(reactions),'structural_quasipositivity_proved':structural,'all_rate_domains_proved':not domain_bad,
        'global_issue_codes':sorted(issues),'proved_boundary_indices':proven,'unproved_boundary_indices':unproved,
        'rate_domain_unproved_reaction_indices':domain_bad,'stoichiometry_unproved_reaction_indices':stoich_bad,
        'negative_fixed_parameter_ids':negative,'nominal_source_initial_nonnegative':not nominal_bad,
        'binary_source_initial_nonnegative':not binary_bad,'negative_or_unresolved_initial_species_indices':sorted(set(nominal_bad+binary_bad)),
        'actual_entry_nonnegative_verified':False,'full_network_positivity_claimed':False,'EIF4E_continuation_assumption_removed':False,
        'runtime_constant_contract':runtime,'counts':{'proved_boundaries':len(proven),'unproved_boundaries':len(unproved),'zero_net_references_after_summing':zero_net},
        'reason_counts':dict(sorted(counts.items())),'representative_witnesses':examples,'canonical_proof_ledger_sha256':contract_digest(proof_ledger),
        'ledger_schema':'source_positivity_ledger_v1','no_native_rate_or_trajectory_evaluation':True,
        'scope':'Sufficient polynomial/rational orthant proof for fixed binary-real source only, conditional on a regular maximal solution; no actual entry, global existence, physical units/clock, rounded machine enclosure or altered-control claim.'}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':163840,'result_path':RESULT,'maximum_result_bytes':RESULT_CAP,'limits':dict(LIMITS),
        'source_sha256':FIXED_PINS[SOURCE],'expected_dynamic_species':1196,'expected_reactions':2998,'new_private_bytes':0,
        'coefficient_interpretation':COEFFICIENT_CONVENTION,'actual_initializer_access':False,'full_network_or_EIF4E_assumption_removal':False}
def require_plan(plan,frozen=True):
    if (any(plan.get(k)!=v for k,v in profile_contract().items())or plan.get('status')not in('DRAFT','FROZEN')
            or set(plan.get('input_sha256',{}))!=set(INPUTS)or plan.get('phase_files')!=list(PHASE_FILES)
            or not re.fullmatch('[0-9a-f]{64}',str(plan.get('metadata_contract_sha256','')))):raise ValueError('Exact lazy13-file source audit profile required')
    if frozen and(plan['status']!='FROZEN'or set(plan.get('approval_sha256',{}))!=set(APPROVALS)):raise ValueError('Frozen root/peer approvals required')
def verify_map(pins):
    for name,sha in pins.items():
        p=ROOT/name
        if Path(name).is_absolute()or'..'in Path(name).parts or p.is_symlink()or not p.is_file()or not p.resolve().is_relative_to(ROOT)or digest(p)!=sha:
            raise ValueError('Pinned public input changed: '+name)
def authenticate(plan):
    if any(plan['input_sha256'].get(n)!=h for n,h in FIXED_PINS.items()):raise ValueError('Fixed source/provenance pins required')
    verify_map(plan['input_sha256'])
    result=read(ROOT/BOUND_RESULT);review=read(ROOT/BOUND_REVIEW);closure=read(ROOT/BOUND_CLOSURE)
    if (result.get('passed')is not True or review.get('passed')is not True or closure.get('independent_replay_passed')is not True
            or result['input_sha256'].get(SOURCE)!=FIXED_PINS[SOURCE]
            or review['result_sha256']!=FIXED_PINS[BOUND_RESULT]or closure['result_sha256']!=FIXED_PINS[BOUND_RESULT]
            or closure['saved_review_sha256']!=FIXED_PINS[BOUND_REVIEW]):raise ValueError('Accepted getter-convention evidence required')
    for name,sha in plan.get('approval_sha256',{}).items():
        verify_map({name:sha})
        if read(ROOT/name).get('passed')is not True:raise ValueError('Passed source-audit approval required')
def contracts():
    """Static public descriptors only; no XML parsing or classification."""
    verify_map(FIXED_PINS)
    binding=read(ROOT/BOUND_RESULT)['runtime_constant_binding']
    if binding!={'parameter_count':3484,'compartment_count':4,'ordered_runtime_constants_sha256':'9d12dd508eec1898a0e7ad712487fdecd54ea08bd5c6d0f63578aeaaa1672bab','passed':True}:
        raise ValueError('Previously authenticated full getter convention changed')
    count=read(ROOT/COUNT_EVIDENCE)
    if count.get('model_sha256')!=FIXED_PINS[SOURCE]or count.get('species_count')!=1196 or count.get('reaction_count')!=2998:
        raise ValueError('Previously recorded same-source native count evidence required')
    return {'schema':'source_positivity_metadata_v1','source':{'path':SOURCE,'sha256':FIXED_PINS[SOURCE]},
        'accepted_runtime_constant_binding':binding,'count_evidence_sha256':FIXED_PINS[COUNT_EVIDENCE],
        'actual_entry_access':False,'expected_dynamic_species':1196,'expected_reactions':2998}
def audit_inputs(plan):
    metadata=contracts()
    if contract_digest(metadata)!=plan['metadata_contract_sha256']:raise ValueError('Frozen public source descriptors changed')
    report=prove_orthant((ROOT/SOURCE).read_bytes(),FIXED_PINS[SOURCE],COEFFICIENT_CONVENTION)
    if report['dynamic_species_count']!=1196 or report['reaction_count']!=2998:raise ValueError('Pinned original source row/reaction count required')
    if report['runtime_constant_contract']!=metadata['accepted_runtime_constant_binding']:raise ValueError('Binary primitive interpretation does not reproduce accepted getter binding')
    return report
def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY);code=sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())+extra
    project=sum(p.stat().st_size for p in ROOT.rglob('*')if p.is_file())+extra;free=shutil.disk_usage(ROOT).free-extra
    future=policy['open_phases'][PHASE]['maximum_complete_project_bytes']-code+sum(v['remaining_bytes']for n,v in policy['open_phases'].items()if n!=PHASE)+policy['reserved_future_output_bytes']
    private=sum(policy.get('new_private_caches',{}).values());usage=resource.getrusage(resource.RUSAGE_SELF)
    memory=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:'))
    if(code>plan['maximum_code_bytes']or project+future>=policy['maximum_project_path_visible_bytes']or free-future-private<policy['minimum_filesystem_free_bytes']
            or memory<LIMITS['prelaunch_MemAvailable_bytes'if prelaunch else'live_MemAvailable_bytes']
            or usage.ru_maxrss*1024>LIMITS['RSS_bytes']or usage.ru_utime+usage.ru_stime>60):raise ValueError('Source audit/global CPU/RSS/free/memory reserve')
    return {'complete_phase_bytes_plus_pending':code,'project_bytes_plus_pending':project,'remaining_project_bytes':future,
        'remaining_private_reserve_bytes':private,'free_bytes_after_pending':free,'MemAvailable_bytes':memory,'CPU_seconds':usage.ru_utime+usage.ru_stime,'peak_RSS_bytes':usage.ru_maxrss*1024}
def run(protocol,expected):
    plan=read(protocol);require_plan(plan);authenticate(plan)
    if digest(protocol)!=expected:raise ValueError('Frozen source audit protocol changed')
    output=ROOT/RESULT
    if output.exists()or output.is_symlink():raise FileExistsError('Fresh source audit result required')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    before=resources(plan,prelaunch=True);started=time.monotonic()
    result={'schema':'source_positivity_audit_result_v1','passed':False,'audit_completed':False,'failure':None,'protocol_sha256':expected,
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'resources_before':before,'new_private_bytes':0,'native_RHS_rate_ODE_LP_HTTP_constructor_calls':0}
    try:
        result['proof']=audit_inputs(plan);result.update(passed=result['proof']['passed'],audit_completed=True)
        authenticate(plan)
        if digest(protocol)!=expected:raise ValueError('Protocol changed after static proof')
        result['all_public_pins_unchanged_after']=True;result['elapsed_seconds']=time.monotonic()-started
        result['resources_after']=resources(plan,extra=len(encoded(result)))
    except Exception as error:result.update(passed=False,failure={'type':type(error).__name__,'message':str(error)})
    payload=encoded(result)
    if len(payload)>RESULT_CAP:
        result={k:result[k]for k in('schema','protocol_sha256','metadata_contract_sha256','input_sha256','approval_sha256')}
        result.update(passed=False,audit_completed=False,failure={'type':'ResultCapError','message':'Source proof exceeded registered result cap.'},
            unretained_candidate_bytes=len(payload),unretained_candidate_sha256=hashlib.sha256(payload).hexdigest());payload=encoded(result)
    spent=sum((ROOT/n).stat().st_size for n in plan['phase_files']if(ROOT/n).is_file())
    if len(payload)>RESULT_CAP or spent+len(payload)>plan['maximum_code_bytes']:raise ValueError('Hard result/complete-phase cap')
    with os.fdopen(os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb')as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'passed':result['passed'],'audit_completed':result['audit_completed'],'result_sha256':digest(output),'bytes':len(payload)}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();raise SystemExit(run(args.run,args.sha256))
