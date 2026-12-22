#!/usr/bin/env python3
"""Prepare reviewed recipes, or execute a separately frozen sparse-LP recipe."""

import argparse
from fractions import Fraction as F
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.exact_support import (
    from_csr,support_union,restrict_operator,verify_flux,si_ceilings,axis_bounds,
    sparse_lp,certify_axes,rectangle_witness,
)
from vhcell.source_exact_lp import (
    require_reviewed_plan,check_phase_budget,verify_projected_feasibility,
    verify_axis_point,wrapped_smoke_fixture,invoke_sparse_cli,
)

PREFLIGHT='results/four_owner_exact_preflight_v2.json'
PHASE='results/resource_budget_phase_v3.json'
TOOL='artifacts/tools/qsopt_ex_v1'
CODE=['src/vhcell/exact_lp.py','src/vhcell/exact_support.py','src/vhcell/source_exact_lp.py',
      'tests/test_exact_support.py','tests/test_source_exact_lp.py',
      'scripts/prepare_four_owner_exact_lp.py','scripts/run_four_owner_exact_lp.py']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text())


def pin_inputs(paths):return {name:digest(ROOT/name) for name in paths}


def authenticate(pins):
    for name,sha in pins.items():
        if not (ROOT/name).resolve().is_relative_to(ROOT) or digest(ROOT/name)!=sha:
            raise ValueError('Reviewed source/input changed: '+name)


def prepare(smoke_path,source_path):
    if smoke_path.exists() or source_path.exists():raise ValueError('Fresh draft recipes required')
    preflight=read(ROOT/PREFLIGHT);phase=read(ROOT/PHASE)
    if preflight['native_source_LP_calls']!=0 or preflight['status']!='PREFLIGHT_ONLY_NO_SOURCE_SOLVE':
        raise ValueError('A no-solve source preflight is required')
    if phase['reserved_future_output_bytes']!=5*1024**2:raise ValueError('Explicit phase3 budget required')
    operator,expected=wrapped_smoke_fixture();text=sparse_lp(operator,line_width=60)
    common={'schema':'vhcell.sparse_exact_feasibility.v1','status':'DRAFT_ROOT_REVIEW_REQUIRED',
        'budget_phase_path':PHASE,'tool_directory':TOOL,'CPU_count':1,
        'maximum_project_path_visible_bytes':1024**3,'minimum_free_bytes':1024**3,
        'capacity_or_physiological_prediction_claim':False,'frozen_micro_core_modified':False}
    smoke={**common,'kind':'wrapped_synthetic_smoke','output_directory':'runs/four_owner_exact_smoke_v1',
        'input_SHA256':pin_inputs(CODE+[PHASE,TOOL+'/installation_receipt.json']),
        'rows':13,'columns':12,'line_width':60,'expected_primal':[str(x) for x in expected],
        'LP_SHA256':hashlib.sha256(text.encode()).hexdigest(),'LP_bytes':len(text.encode()),
        'maximum_artifact_bytes':128*1024,'metadata_reserve_bytes':5*1024**2-128*1024,
        'total_seconds':30,'child_CPU_seconds':5,'child_wall_seconds':10,
        'per_file_bytes':64*1024,'each_log_bytes':16*1024,'source_model_LP':False}
    pins={**preflight['input_SHA256'],**pin_inputs(CODE+[PREFLIGHT,PHASE,TOOL+'/installation_receipt.json',
        'results/four_owner_exact_preflight_independent_review_v2.json'])}
    source={**common,'kind':'four_owner_source_axes','output_directory':'runs/four_owner_exact_source_v1',
        'input_SHA256':pins,'preflight':PREFLIGHT,'axes':preflight['axes'],
        'required_smoke_summary':'runs/four_owner_exact_smoke_v1/summary.json',
        'required_smoke_protocol_SHA256':'TO_BE_PINNED_AFTER_ROOT_SMOKE_REVIEW',
        'required_smoke_summary_SHA256':'TO_BE_PINNED_AFTER_PASS',
        'maximum_artifact_bytes':4*1024**2,'metadata_reserve_bytes':1024**2,
        'total_seconds':300,'child_CPU_seconds':60,'child_wall_seconds':70,
        'per_file_bytes':512*1024,'each_log_bytes':64*1024,'source_model_LP':True,
        'source_support_failure_scope':'Restricted failure is not full-model infeasibility',
        'owner_region_scope':'Common zero-event baseline plus four exact4xaxis feasible points imply independent ceiling rectangle; no capacity maximum',
        'exact_unit_recipe':'Accepted binary64 mol/s ceilings times3600000 divided by exact100pg=1/10000000000g'}
    authenticate(smoke['input_SHA256']);authenticate(source['input_SHA256'])
    for path,plan in [(smoke_path,smoke),(source_path,source)]:
        with path.open('x') as handle:json.dump(plan,handle,indent=2);handle.write('\n')
    print(json.dumps({'smoke_protocol_SHA256':digest(smoke_path),'source_DRAFT_SHA256':digest(source_path),
        'smoke_LP_bytes':len(text.encode()),'source_four_LP_bytes':preflight['total_four_LP_bytes'],
        'CLI_calls':0}))


def rebuild_source(preflight):
    """Recreate from native context and retained coefficients, never builders."""
    import cobra,swiglpk
    from cobra.util.array import create_stoichiometric_matrix
    def forbidden(*args,**kwargs):raise AssertionError('COBRA/GLPK optimization forbidden')
    cobra.Model.optimize=forbidden;cobra.Model.slim_optimize=forbidden
    for name in ['glp_simplex','glp_exact','glp_interior','glp_intopt']:
        if hasattr(swiglpk,name):setattr(swiglpk,name,forbidden)
    spec=importlib.util.spec_from_file_location('reviewed_source_preflight',ROOT/'scripts/prepare_four_owner_exact_lp.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    summary=read(module.RUN/'summary.json');audits=[entry['audit'] for entry in summary['contexts']['Human2_Ham_QC']['tasks']]
    model=cobra.io.read_sbml_model(str(ROOT/'artifacts/metabolism/human2.xml'))
    module.hams_medium(model,ROOT/'artifacts/metabolism/human2_tasks.txt',summary['Human2_QC_medium'])
    for audit in audits:
        for change in audit['disabled_background']:
            reaction=model.reactions.get_by_id(change['reaction'])
            if tuple(reaction.bounds)!=tuple(change['old_bounds']) or change['new_bounds']!=[0,0]:
                raise ValueError('Exact source background-bound history changed')
            reaction.bounds=(0,0)
        token=audit.get('chain_metabolite',audit.get('polymer_metabolite'))
        if token in model.metabolites:raise ValueError('New token identity collision')
        model.add_metabolites([cobra.Metabolite(token,formula=audit['formal_formula'],
            charge=audit['formal_charge'],compartment=audit.get('compartment','c'))])
        task=cobra.Reaction(audit['translation_reaction'],lower_bound=0,upper_bound=1000)
        coefficients=audit.get('translation_stoichiometry',audit.get('polymerization_stoichiometry'))
        task.add_metabolites({model.metabolites.get_by_id(key):value for key,value in coefficients.items()})
        if task.check_mass_balance():raise ValueError('Retained task chemistry differs')
        drain=cobra.Reaction(audit['delivery_reaction'],lower_bound=0,upper_bound=1000)
        drain.add_metabolites({model.metabolites.get_by_id(token):-1})
        if task.id in model.reactions or drain.id in model.reactions:raise ValueError('New task identity collision')
        model.add_reactions([task,drain])
    ids=[r.id for r in model.reactions]
    full=from_csr(create_stoichiometric_matrix(model,array_type='lil').tocsr(),
        [r.bounds for r in model.reactions],[m.id for m in model.metabolites],ids)
    module.verify_only_source_linear_constraints(model,full)
    zeros=[];peaks=[]
    for i in range(4):
        with np.load(module.RUN/('Human2_Ham_QC_endpoint_'+str(i)+'.npz'),allow_pickle=False) as saved:
            if saved['ids'].tolist()!=ids:raise ValueError('Source reaction order changed')
            zeros.append(saved['zero']);peaks.append(saved['peak'])
    allowed=support_union(full,np.asarray(zeros+peaks,dtype=np.float64));projection=restrict_operator(full,allowed)
    if (module.operator_hash(full)!=preflight['full_operator_SHA256']
            or module.operator_hash(projection['operator'])!=preflight['projected_operator_SHA256']
            or list(allowed)!=preflight['allowed_column_indices']
            or list(projection['kept_rows'])!=preflight['kept_source_rows']):
        raise ValueError('Complete source operator/support differs from reviewed preflight')
    baseline=tuple(F.from_float(float(x)) for x in zeros[0])
    verify_flux(full,baseline,allowed=allowed)
    pairs=tuple((ids.index(a['translation_reaction']),ids.index(a['delivery_reaction'])) for a in audits)
    if [a['event'] for a in audits]!=preflight['owner_events'] or [list(p) for p in pairs]!=preflight['owner_pairs_full_source_indices']:
        raise ValueError('Independent source owners changed')
    ceilings=si_ceilings([summary['protocol']['birth_rate_ceiling_mol_s'][name] for name in preflight['owner_events']])
    return full,projection,baseline,pairs,ceilings


def vector_hash(values):
    checksum=hashlib.sha256()
    for i,value in enumerate(values):checksum.update((str(i)+':'+str(value)+'\n').encode())
    return checksum.hexdigest()


def run(protocol_path,expected_sha):
    started=time.monotonic();plan=read(protocol_path)
    require_reviewed_plan(plan,digest(protocol_path),expected_sha)
    authenticate(plan['input_SHA256'])
    if (plan.get('schema')!='vhcell.sparse_exact_feasibility.v1'
            or plan.get('kind') not in {'wrapped_synthetic_smoke','four_owner_source_axes'}
            or not 0<plan['maximum_artifact_bytes']<=4*1024**2
            or not 0<plan['total_seconds']<=300):
        raise ValueError('Unsupported reviewed recipe scope or hard caps')
    if not plan['budget_phase_path'] in plan['input_SHA256']:raise ValueError('Pinned explicit budget phase required')
    phase=read(ROOT/plan['budget_phase_path'])
    if (phase['reserved_future_output_bytes']!=plan['maximum_artifact_bytes']+plan['metadata_reserve_bytes']
            or phase['maximum_project_path_visible_bytes']!=1024**3 or phase['minimum_filesystem_free_bytes']!=1024**3):
        raise ValueError('Exact reviewed phase budget differs')
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    output=(ROOT/plan['output_directory']).resolve()
    if not output.is_relative_to(ROOT):raise ValueError('Output must stay in project')
    def guard(additional):
        used=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) if output.exists() else 0
        project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        check_phase_budget(project,used,additional,shutil.disk_usage(ROOT).free,
                           plan['maximum_artifact_bytes'],plan['metadata_reserve_bytes'])
    guard(32768);output.mkdir(parents=True,exist_ok=False)
    (output/'manifest.json').write_text(json.dumps({'protocol_SHA256':expected_sha,'protocol':plan},indent=2)+'\n')
    def invoke(text,name,rows,columns):
        if time.monotonic()-started+plan['child_wall_seconds']+5>plan['total_seconds']:
            raise RuntimeError('Insufficient whole-job time budget for another bounded child')
        return invoke_sparse_cli(text,ROOT/plan['tool_directory'],output/name,rows=rows,columns=columns,
            cpu_seconds=plan['child_CPU_seconds'],wall_seconds=plan['child_wall_seconds'],
            file_bytes=plan['per_file_bytes'],log_bytes=plan['each_log_bytes'],phase_guard=guard)
    try:
        if plan['kind']=='wrapped_synthetic_smoke':
            full,expected=wrapped_smoke_fixture();projection=restrict_operator(full,tuple(range(12)))
            text=sparse_lp(full,line_width=plan['line_width'])
            if len(text.encode())>16384 or hashlib.sha256(text.encode()).hexdigest()!=plan['LP_SHA256']:
                raise ValueError('Reviewed wrapped synthetic LP changed')
            parsed=invoke(text,'wrapped',13,12)
            point,proof=verify_projected_feasibility(full,projection,parsed)
            if point!=expected or [str(x) for x in point]!=plan['expected_primal']:
                raise ValueError('Wrapped CLI changed exact synthetic primal')
            result={'kind':plan['kind'],'passed':True,'proof':proof,'point_SHA256':vector_hash(point),
                    'native_CLI_calls':1,'source_model_LP_calls':0}
        elif plan['kind']=='four_owner_source_axes':
            smoke_path=ROOT/plan['required_smoke_summary']
            if plan['input_SHA256'].get(plan['required_smoke_summary'])!=plan['required_smoke_summary_SHA256']:
                raise ValueError('Successful synthetic summary must itself be an explicit registered input')
            if digest(smoke_path)!=plan['required_smoke_summary_SHA256']:
                raise ValueError('Exact successful wrapped-parser smoke must be sealed first')
            smoke=read(smoke_path)
            if smoke.get('passed') is not True or smoke.get('kind')!='wrapped_synthetic_smoke' or smoke['protocol_SHA256']!=plan['required_smoke_protocol_SHA256']:
                raise ValueError('Wrong/unreviewed wrapped-parser result')
            smoke_artifacts={str((smoke_path.parent/name).relative_to(ROOT)):sha for name,sha in smoke['file_SHA256'].items()}
            authenticate(smoke_artifacts)
            preflight=read(ROOT/plan['preflight'])
            if plan['axes']!=preflight['axes']:raise ValueError('Reviewed owner/axis recipe differs from preflight')
            full,projection,baseline,pairs,ceilings=rebuild_source(preflight)
            points=[];checks=[]
            for i,axis in enumerate(plan['axes']):
                native_bounds=axis_bounds(full,pairs,ceilings,i)
                text=sparse_lp(projection['operator'],bounds=tuple(native_bounds[j] for j in projection['allowed']))
                if hashlib.sha256(text.encode()).hexdigest()!=axis['LP_SHA256'] or len(text.encode())!=axis['LP_bytes']:
                    raise ValueError('Exact reviewed source LP bytes changed')
                parsed=invoke(text,'axis_'+str(i),len(projection['operator'].rows),len(projection['allowed']))
                point,proof=verify_projected_feasibility(full,projection,parsed)
                verify_axis_point(full,point,pairs,ceilings,i);points.append(point)
                checks.append({'event':axis['event'],'point_SHA256':vector_hash(point),
                    'requested_mmol_gDW_h':str(4*ceilings[i]),'proof':proof})
            region=certify_axes(full,baseline,points,pairs,ceilings,projection['allowed'])
            corner=rectangle_witness(baseline,points,ceilings,ceilings)
            verify_flux(full,corner,allowed=projection['allowed'])
            authenticate(smoke_artifacts)
            result={'kind':plan['kind'],'passed':True,'full_operator_SHA256':preflight['full_operator_SHA256'],
                    'baseline_SHA256':vector_hash(baseline),'axes':checks,'rectangle_certificate':region,
                    'ceiling_corner_SHA256':vector_hash(corner),'native_CLI_calls':4,'source_model_LP_calls':4,
                    'source_support_infeasibility_is_not_full_model_infeasibility':True}
        else:raise ValueError('Unknown reviewed recipe kind')
        authenticate(plan['input_SHA256'])
        if digest(protocol_path)!=expected_sha:raise ValueError('Frozen recipe changed')
        result.update({'protocol_SHA256':expected_sha,'wall_seconds':time.monotonic()-started,
            'capacity_or_physiology_claim':False,'input_SHA256':plan['input_SHA256'],
            'file_SHA256':{str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}})
        payload=json.dumps(result,indent=2)+'\n';guard(len(payload.encode()))
        (output/'summary.json').write_text(payload)
        print(json.dumps({'passed':True,'output':str(output),'wall_seconds':result['wall_seconds']}))
    except Exception as error:
        (output/'failure.json').write_text(json.dumps({'error':str(error),'protocol_SHA256':expected_sha,
            'full_model_infeasibility_claim':False,'wall_seconds':time.monotonic()-started},indent=2)+'\n')
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    draft=commands.add_parser('prepare');draft.add_argument('--smoke',type=Path,required=True);draft.add_argument('--source',type=Path,required=True)
    execute=commands.add_parser('run');execute.add_argument('--protocol',type=Path,required=True);execute.add_argument('--protocol-sha',required=True)
    args=parser.parse_args()
    if Path.cwd().resolve()!=ROOT:raise ValueError('Exact project root required')
    if args.command=='prepare':prepare(args.smoke,args.source)
    else:run(args.protocol,args.protocol_sha)


if __name__=='__main__':main()
