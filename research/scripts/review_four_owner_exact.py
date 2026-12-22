#!/usr/bin/env python3
"""Independent rational replay of retained source points; never run a solver.

The matrix is reconstructed through actual symbolic constraint pairs, rather
than through the production CSR/feasibility/witness helpers. Only the pinned
native context and already audited task coefficients are used.
"""

import argparse
from datetime import datetime,timezone
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL_SHA='dc73d9cbc9dba36663d373cce94be9d1cb0f8350c3adbf0a240ad6ac36f46976'
RUN=ROOT/'runs/four_owner_exact_source_v1'


def read_primal(text,columns,rows):
    """Independently parse sparse exact native coordinates and zero objective."""
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    if lines[:2]!=['status = OPTIMAL','status OPTIMAL']:
        raise ValueError('An exact optimal-status zero-objective point is required')
    headers=['VARS:','REDUCED COST:','PI:','SLACK:'];section=-1;seen=[set() for _ in headers]
    point=[F(0)]*columns;objective=None
    for line in lines[2:]:
        if line.startswith('Value = '):
            if objective is not None or section!=-1:raise ValueError('Misplaced objective')
            objective=F(line[8:]);continue
        if line in headers:
            if section+1>=4 or line!=headers[section+1]:raise ValueError('Invalid section order')
            section+=1;continue
        match=re.fullmatch(r'([xr])(0|[1-9][0-9]*) = ([+-]?[0-9]+(?:/[1-9][0-9]*)?)',line)
        if section<0 or match is None:raise ValueError('Malformed exact native record')
        prefix,index,token=match.groups();index=int(index)
        if (prefix!=('x' if section<2 else 'r') or index>=(columns if section<2 else rows)
                or index in seen[section]):raise ValueError('Unknown or duplicate native coordinate')
        value=F(token)
        if max(value.numerator.bit_length(),value.denominator.bit_length())>4096:
            raise ValueError('Native rational exceeds reviewed parser domain')
        seen[section].add(index)
        if section==0:point[index]=value
    if objective!=0 or section!=3:raise ValueError('Incomplete or nonzero-objective point')
    return tuple(point)


def check_sparse(rows,bounds,point,allowed):
    """Check every original row/bound and every restricted literal zero."""
    if len(point)!=len(bounds):raise ValueError('Full source vector required')
    allowed=set(allowed)
    for j,(value,(lo,hi)) in enumerate(zip(point,bounds)):
        if not lo<=value<=hi or (j not in allowed and value!=0):
            raise ValueError('Full source bound or excluded-zero violation')
    for row in rows:
        if sum((coefficient*point[j] for j,coefficient in row),F(0))!=0:
            raise ValueError('Full source exact balance violation')


def check_family(rows,bounds,allowed,baseline,axes,pairs,ceilings):
    """Recheck all four axes, then independently check all sixteen corners."""
    if (len(axes)!=4 or len(pairs)!=4 or len(ceilings)!=4 or any(b<=0 for b in ceilings)
            or len({j for pair in pairs for j in pair})!=8 or any(len(pair)!=2 for pair in pairs)):
        raise ValueError('Four independent positive owner axes required')
    check_sparse(rows,bounds,baseline,allowed)
    if any(baseline[j]!=0 for pair in pairs for j in pair):raise ValueError('Baseline event offset')
    for i,point in enumerate(axes):
        check_sparse(rows,bounds,point,allowed)
        for owner,pair in enumerate(pairs):
            if any(point[j]!=(4*ceilings[i] if owner==i else 0) for j in pair):
                raise ValueError('Axis scale, delivery or cross-owner zero differs')
    corners=[]
    for bits in itertools.product([0,1],repeat=4):
        requested=[b*bit for b,bit in zip(ceilings,bits)]
        weights=[q/(4*b) for q,b in zip(requested,ceilings)];background=1-sum(weights)
        if background<0:raise ValueError('Invalid convex weights')
        point=tuple(background*base+sum((w*axis[j] for w,axis in zip(weights,axes)),F(0))
                    for j,base in enumerate(baseline))
        check_sparse(rows,bounds,point,allowed)
        if any(point[j]!=requested[i] for i,pair in enumerate(pairs) for j in pair):
            raise ValueError('Corner owner coordinates differ')
        corners.append(point)
    return {'corner_count':len(corners),'full_points_checked':21,'full_row_checks':21*len(rows),
        'full_bound_checks':21*len(bounds),'baseline_all_fluxes_zero':not any(baseline),
        'ceiling_corner':corners[-1]}


def binary64(value):
    value=float(value)
    if not math.isfinite(value):raise ValueError('Finite stored binary64 required')
    return F(*value.as_integer_ratio())


def rebuild_independently(summary):
    """Use native inputs/audits, with all optimizer entry points prohibited."""
    import cobra
    import swiglpk
    calls=[]
    def forbidden(*args,**kwargs):
        calls.append(1);raise AssertionError('Independent replay must never optimize')
    cobra.Model.optimize=forbidden;cobra.Model.slim_optimize=forbidden
    for name in ['glp_simplex','glp_exact','glp_interior','glp_intopt']:
        if hasattr(swiglpk,name):setattr(swiglpk,name,forbidden)
    model=cobra.io.read_sbml_model(str(ROOT/'artifacts/metabolism/human2.xml'))
    for reaction in model.boundary:
        if len(reaction.metabolites)!=1:raise ValueError('Unexpected native boundary')
        coefficient=next(iter(reaction.metabolites.values()));lo,hi=reaction.bounds
        lo,hi=(max(lo,0),hi) if coefficient<0 else (lo,min(hi,0))
        if coefficient==0 or lo>hi:raise ValueError('Contradictory boundary closure')
        reaction.bounds=lo,hi
    medium=summary['Human2_QC_medium']
    if medium['unresolved']:raise ValueError('Unresolved accepted medium')
    for name,entry in medium['opened'].items():
        reaction=model.reactions.get_by_id(name);met,coefficient=next(iter(reaction.metabolites.items()))
        label,compartment=entry['metabolite'].rsplit('[',1)
        if met.name.casefold()!=label.casefold() or met.compartment!=compartment.rstrip(']'):
            raise ValueError('Accepted medium identity differs from native input')
        if coefficient<0:reaction.lower_bound=-entry['uptake_cap']
        else:reaction.upper_bound=entry['uptake_cap']
    audits=[task['audit'] for task in summary['contexts']['Human2_Ham_QC']['tasks']]
    for audit in audits:
        for change in audit['disabled_background']:
            reaction=model.reactions.get_by_id(change['reaction'])
            if list(reaction.bounds)!=change['old_bounds'] or change['new_bounds']!=[0,0]:
                raise ValueError('Native background history differs')
            reaction.bounds=0,0
        token=audit.get('chain_metabolite',audit.get('polymer_metabolite'))
        if token in model.metabolites:raise ValueError('Token identity collision')
        model.add_metabolites([cobra.Metabolite(token,formula=audit['formal_formula'],
            charge=audit['formal_charge'],compartment=audit.get('compartment','c'))])
        task=cobra.Reaction(audit['translation_reaction'],lower_bound=0,upper_bound=1000)
        coefficients=audit.get('translation_stoichiometry',audit.get('polymerization_stoichiometry'))
        task.add_metabolites({model.metabolites.get_by_id(k):v for k,v in coefficients.items()})
        drain=cobra.Reaction(audit['delivery_reaction'],lower_bound=0,upper_bound=1000)
        drain.add_metabolites({model.metabolites.get_by_id(token):-1})
        model.add_reactions([task,drain])
    ids=[r.id for r in model.reactions];rowids=[m.id for m in model.metabolites]
    if len(model.variables)!=2*len(ids) or set(model.constraints.keys())!=set(rowids):
        raise ValueError('Extra or absent source LP variables/constraints')
    rowindex={name:i for i,name in enumerate(rowids)};expected=[{} for _ in rowids];bounds=[];variables={}
    for j,reaction in enumerate(model.reactions):
        fwd,rev=reaction.forward_variable,reaction.reverse_variable
        if fwd.type!='continuous' or rev.type!='continuous':raise ValueError('Unexpected source variable type')
        variables[fwd.name]=(j,1);variables[rev.name]=(j,-1)
        net=(binary64(fwd.lb)-binary64(rev.ub),binary64(fwd.ub)-binary64(rev.lb))
        bound=tuple(binary64(x) for x in reaction.bounds)
        if net!=bound:raise ValueError('Forward/reverse net bound differs from native bound')
        bounds.append(bound)
        for metabolite,coefficient in reaction.metabolites.items():
            if coefficient:expected[rowindex[metabolite.id]][j]=binary64(coefficient)
    rows=[]
    for i,name in enumerate(rowids):
        constraint=model.constraints[name]
        if constraint.lb!=0 or constraint.ub!=0:raise ValueError('Nonhomogeneous source equality')
        positive,negative={},{}
        for variable,coefficient in constraint.expression.as_coefficients_dict().items():
            if not coefficient:continue
            identity=getattr(variable,'name',None)
            if identity not in variables:raise ValueError('Additional/nonlinear source term')
            j,sign=variables[identity];(positive if sign==1 else negative)[j]=binary64(coefficient)
        if positive!=expected[i] or negative!={j:-v for j,v in positive.items()}:
            raise ValueError('Symbolic/source stoichiometric coefficient differs')
        rows.append(tuple(sorted(positive.items())))
    pairs=[(ids.index(a['translation_reaction']),ids.index(a['delivery_reaction'])) for a in audits]
    if calls:raise AssertionError('Optimizer entry point was reached')
    return rowids,ids,rows,bounds,pairs,[a['event'] for a in audits]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def operator_digest(rowids,ids,rows,bounds):
    h=hashlib.sha256()
    for key,names in [('row_ids',rowids),('column_ids',ids)]:
        for name in names:h.update((key+' '+name+'\n').encode())
    for i,row in enumerate(rows):
        h.update(('rhs '+str(i)+' 0\n').encode())
        for j,value in row:h.update((str(i)+' '+str(j)+' '+str(value)+'\n').encode())
    for j,(lo,hi) in enumerate(bounds):h.update(('bound '+str(j)+' '+str(lo)+' '+str(hi)+'\n').encode())
    return h.hexdigest()


def vector_digest(point):
    return hashlib.sha256(''.join(f'{j}:{value}\n' for j,value in enumerate(point)).encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--summary-sha',required=True);args=parser.parse_args()
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    output=ROOT/'results/four_owner_exact_source_independent_review_v1.json'
    if output.exists():raise ValueError('Fresh independent receipt required')
    result=json.loads((RUN/'summary.json').read_text());manifest=json.loads((RUN/'manifest.json').read_text())
    if sha(RUN/'summary.json')!=args.summary_sha or result.get('passed') is not True:
        raise ValueError('An explicitly pinned successful source result is required')
    protocol=ROOT/'models/four_owner_exact_source_protocol_v1.json';plan=json.loads(protocol.read_text())
    if sha(protocol)!=PROTOCOL_SHA or result['protocol_SHA256']!=PROTOCOL_SHA or manifest['protocol']!=plan:
        raise ValueError('Final source registration differs')
    def authenticate():
        for name,digest in plan['input_SHA256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Changed source input: '+name)
        for name,digest in result['file_SHA256'].items():
            if sha(RUN/name)!=digest:raise ValueError('Changed saved artifact: '+name)
    authenticate()
    if set(result['file_SHA256'])!={str(p.relative_to(RUN)) for p in RUN.rglob('*') if p.is_file()}-{'summary.json'}:
        raise ValueError('Unexpected saved artifact layout')
    accepted=json.loads((ROOT/'runs/pten_dusp6_resources_v1/summary.json').read_text())
    preflight=json.loads((ROOT/plan['preflight']).read_text())
    rowids,ids,rows,bounds,pairs,events=rebuild_independently(accepted)
    fullhash=operator_digest(rowids,ids,rows,bounds)
    if fullhash!=preflight['full_operator_SHA256'] or events!=preflight['owner_events']:
        raise ValueError('Independently assembled full source operator differs')
    import numpy as np
    support={j for j,(lo,hi) in enumerate(bounds) if not lo<=0<=hi};zeros=[]
    for i in range(4):
        with np.load(ROOT/f'runs/pten_dusp6_resources_v1/Human2_Ham_QC_endpoint_{i}.npz',allow_pickle=False) as saved:
            if saved['ids'].tolist()!=ids:raise ValueError('Saved/native ID order differs')
            support.update(np.flatnonzero(saved['zero']!=0).tolist());support.update(np.flatnonzero(saved['peak']!=0).tolist())
            zeros.append(tuple(binary64(x) for x in saved['zero']))
    allowed=sorted(support)
    if allowed!=preflight['allowed_column_indices'] or not all(point==zeros[0] for point in zeros):
        raise ValueError('Independent support/baseline differs')
    ceilings=[binary64(accepted['protocol']['birth_rate_ceiling_mol_s'][event])*3600000/F(1,10**10) for event in events]
    axes=[];axis_records=[]
    for i,event in enumerate(events):
        case=RUN/f'axis_{i}';exitrecord=json.loads((case/'exit.json').read_text())
        if exitrecord['returncode']!=0 or sha(case/'problem.lp')!=preflight['axes'][i]['LP_SHA256']:
            raise ValueError('Raw child exit or LP identity differs')
        if (case/'solution.sol').stat().st_size>524288:raise ValueError('Solution exceeds registered cap')
        reduced=read_primal((case/'solution.sol').read_text(),len(allowed),preflight['projected_rows'])
        point=[F(0)]*len(ids)
        for j,value in zip(allowed,reduced):point[j]=value
        axes.append(tuple(point))
        if vector_digest(point)!=result['axes'][i]['point_SHA256']:raise ValueError('Saved full-point digest differs')
        axis_records.append({'event':event,'requested_mmol_gDW_h':str(4*ceilings[i]),'point_sha256':vector_digest(point)})
    proof=check_family(rows,bounds,allowed,zeros[0],axes,pairs,ceilings)
    if vector_digest(proof.pop('ceiling_corner'))!=result['ceiling_corner_SHA256']:
        raise ValueError('Independent rectangle-corner digest differs')
    authenticate()
    report={'schema_version':1,'passed':True,'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'reviewer':'metabolism_baseline independent of source runner author','protocol_sha256':PROTOCOL_SHA,
        'summary_sha256':args.summary_sha,'full_operator_sha256':fullhash,
        'full_rows':len(rows),'full_columns':len(ids),'full_nonzero_coefficients':sum(map(len,rows)),
        'source_input_pins_checked':len(plan['input_SHA256']),'saved_artifact_hashes_checked':len(result['file_SHA256']),
        'restricted_support_columns':len(allowed),'excluded_columns_lifted_to_literal_zero':len(ids)-len(allowed),
        'axis_records':axis_records,'independent_full_point_and_corner_checks':proof,
        'operator_source':'Actual symbolic forward/reverse constraint pairs, independently compared with native reaction stoichiometry and net bounds; no production CSR/feasibility/witness helpers imported.',
        'proof':'Four exact4Bi axes and one common zero-event baseline imply the independent0<=qi<=Bi rectangle by nonnegative weightsqi/(4Bi), with residual baseline weight1-sum(weights). All16corners additionally checked.',
        'optimizer_or_CLI_calls_by_reviewer':0,'native_ODE_or_JIT_calls_by_reviewer':0,
        'source_model_constructed_for_metadata_replay':True,'native_inputs_and_saved_results_unchanged':True,
        'code_sha256':{'reviewer':sha(__file__),'tests':sha(ROOT/'tests/test_exact_source_review.py')},
        'limits':['Conditional resource feasibility for this stored binary64 Human2operator and cost references, not peakcapacity,physiology, humanME or qMINOS equivalence.','No source solve, refit, tolerance or bound change was made by reviewer.']}
    payload=(json.dumps(report,indent=2)+'\n').encode()
    if (len(payload)>32768 or sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+len(payload)+5242880>=1073741824
            or shutil.disk_usage(ROOT).free-len(payload)<=1073741824):raise RuntimeError('Review metadata/resource guard failed')
    output.write_bytes(payload);print(json.dumps({'output':str(output),'sha256':sha(output),'bytes':len(payload),**proof}))


if __name__=='__main__':main()
