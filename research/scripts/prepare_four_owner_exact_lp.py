#!/usr/bin/env python3
"""Source-only exact-LP preflight. There is deliberately no solve command."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
from datetime import datetime,timezone
from fractions import Fraction as F
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.exact_support import from_csr,support_union,restrict_operator,verify_flux,si_ceilings,axis_bounds,sparse_lp

RUN=ROOT/'runs/pten_dusp6_resources_v1'
SUMMARY_SHA='2642c1a321030cceaa517aeef17d48bc99174093f1a85c2292581b13ce228d03'
EVENTS=['PTEN_RNA','PTEN_protein','DUSP6_RNA','DUSP6_protein']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hams_medium(model,tasks_path,accepted):
    """Independent source-context reconstruction, without a task builder."""
    with tasks_path.open(encoding='utf-8-sig',newline='') as handle:
        entries=list(csv.DictReader(handle,delimiter='\t'))
    tokens=[];inside=False
    for row in entries:
        if row.get('ID','').strip():
            if inside:break
            inside=row['ID'].strip()=='GR'
        if inside and row.get('IN','').strip():tokens.extend(row['IN'].strip().split(';'))
    if not tokens:raise ValueError('No native GR medium')
    for reaction in model.boundary:
        if len(reaction.metabolites)!=1:raise ValueError('Non-singleton native boundary')
        coefficient=next(iter(reaction.metabolites.values()))
        lo,hi=reaction.bounds
        if coefficient<0:lo=max(lo,0.)
        elif coefficient>0:hi=min(hi,0.)
        else:raise ValueError('Zero boundary coefficient')
        if lo>hi:raise ValueError('Closing native uptake creates an unsupported contradictory bound')
        reaction.bounds=(lo,hi)
    opened={}
    for token in tokens:
        name,compartment=token.rsplit('[',1);compartment=compartment.rstrip(']')
        matches=[r for r in model.boundary if len(r.metabolites)==1
            and next(iter(r.metabolites)).compartment in {'e','s'}
            and next(iter(r.metabolites)).compartment==compartment
            and next(iter(r.metabolites)).name.casefold()==name.casefold()]
        if not matches:raise ValueError('Unresolved source medium token: '+token)
        cap=1000. if name in {'O2','H2O'} else 1.
        for reaction in matches:
            if next(iter(reaction.metabolites.values()))<0:reaction.lower_bound=-cap
            else:reaction.upper_bound=cap
            opened[reaction.id]={'metabolite':token,'uptake_cap':cap}
    if accepted['unresolved'] or opened!=accepted['opened']:
        raise ValueError('Reconstructed source medium differs from accepted context')
    return opened


def verify_only_source_linear_constraints(model,operator):
    """Account for every imported constraint, not merely the exported matrix."""
    if set(model.constraints.keys())!=set(operator.row_ids):
        raise ValueError('Additional/missing native LP constraints')
    if len(model.variables)!=2*len(operator.column_ids) or any(v.type!='continuous' for v in model.variables):
        raise ValueError('Unexpected variable type or extra variable')
    for name,row in zip(operator.row_ids,operator.rows):
        constraint=model.constraints[name]
        if constraint.lb!=0 or constraint.ub!=0:raise ValueError('Source row is not homogeneous equality')
        expected={}
        for j,coefficient in row:
            reaction=model.reactions[j]
            expected[reaction.forward_variable.name]=coefficient
            expected[reaction.reverse_variable.name]=-coefficient
        terms=constraint.expression.as_coefficients_dict()
        if any(not hasattr(key,'name') for key,value in terms.items() if value!=0):
            raise ValueError('A source constraint contains a constant/nonlinear term')
        # optlang str(variable) includes displayed bounds; .name is its
        # identifier. Numeric values retain the same exact binary64 check.
        actual={key.name:F.from_float(float(value)) for key,value in terms.items() if value!=0}
        if actual!=expected:raise ValueError('Extra/nonlinear/changed source constraint: '+name)
    return {'stoichiometric_equalities':len(operator.row_ids),'additional_constraints':0,
            'continuous_forward_reverse_variables':len(model.variables)}


def operator_hash(operator):
    checksum=hashlib.sha256()
    for key in ['row_ids','column_ids']:
        for name in getattr(operator,key):checksum.update((key+' '+name+'\n').encode())
    for i,(row,rhs) in enumerate(zip(operator.rows,operator.rhs)):
        checksum.update(('rhs '+str(i)+' '+str(rhs)+'\n').encode())
        for j,value in row:checksum.update((str(i)+' '+str(j)+' '+str(value)+'\n').encode())
    for j,(lo,hi) in enumerate(operator.bounds):checksum.update(('bound '+str(j)+' '+str(lo)+' '+str(hi)+'\n').encode())
    return checksum.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--draft',type=Path,required=True);args=parser.parse_args()
    if Path.cwd().resolve()!=ROOT:raise ValueError('Exact project root required')
    if args.output.exists() or args.draft.exists():raise ValueError('Fresh preflight outputs required')
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    started=time.monotonic();summary_path=RUN/'summary.json'
    if digest(summary_path)!=SUMMARY_SHA:raise ValueError('Accepted source summary changed')
    summary=json.loads(summary_path.read_text());plan=summary['protocol']
    if not summary['passed'] or summary['source_code_and_prior_outputs_unchanged'] is not True:
        raise ValueError('Accepted four-owner source result required')
    pins={str(summary_path.relative_to(ROOT)):SUMMARY_SHA,**plan['input_sha256']}
    for name,sha in summary['artifact_sha256'].items():
        if name.startswith('Human2_Ham_QC_') or name=='manifest.json':pins[str((RUN/name).relative_to(ROOT))]=sha
    for path in [Path(__file__),ROOT/'src/vhcell/exact_support.py',ROOT/'tests/test_exact_support.py',
                 ROOT/'src/vhcell/exact_lp.py',ROOT/'artifacts/tools/qsopt_ex_v1/installation_receipt.json']:
        pins[str(path.relative_to(ROOT))]=digest(path)
    def authenticate():
        for name,sha in pins.items():
            if digest(ROOT/name)!=sha:raise ValueError('Preflight source/input changed: '+name)
    authenticate()
    import cobra,swiglpk
    from cobra.util.array import create_stoichiometric_matrix
    calls={'optimizer_calls':0,'task_builder_calls':0}
    def prohibited(*args,**kwargs):
        calls['optimizer_calls']+=1
        raise AssertionError('Source optimization is forbidden in preflight')
    cobra.Model.optimize=prohibited;cobra.Model.slim_optimize=prohibited
    for name in ['glp_simplex','glp_exact','glp_interior','glp_intopt']:
        if hasattr(swiglpk,name):setattr(swiglpk,name,prohibited)
    model=cobra.io.read_sbml_model(str(ROOT/'artifacts/metabolism/human2.xml'))
    medium=hams_medium(model,ROOT/'artifacts/metabolism/human2_tasks.txt',summary['Human2_QC_medium'])
    audits=[task['audit'] for task in summary['contexts']['Human2_Ham_QC']['tasks']]
    if [audit['event'] for audit in audits]!=EVENTS:raise ValueError('Four independent owner order changed')
    for audit in audits:
        for change in audit['disabled_background']:
            reaction=model.reactions.get_by_id(change['reaction'])
            if tuple(reaction.bounds)!=tuple(change['old_bounds']) or change['new_bounds']!=[0,0]:
                raise ValueError('Source background-bound history differs')
            reaction.bounds=(0,0)
        token=audit.get('chain_metabolite',audit.get('polymer_metabolite'))
        if token in model.metabolites:raise ValueError('New token collides with native species')
        model.add_metabolites([cobra.Metabolite(token,formula=audit['formal_formula'],
            charge=audit['formal_charge'],compartment=audit.get('compartment','c'))])
        coefficients=audit.get('translation_stoichiometry',audit.get('polymerization_stoichiometry'))
        task=cobra.Reaction(audit['translation_reaction'],lower_bound=0,upper_bound=1000)
        task.add_metabolites({model.metabolites.get_by_id(name):value for name,value in coefficients.items()})
        if task.check_mass_balance():raise ValueError('Retained task chemistry no longer balances')
        drain=cobra.Reaction(audit['delivery_reaction'],lower_bound=0,upper_bound=1000)
        drain.add_metabolites({model.metabolites.get_by_id(token):-1})
        if task.id in model.reactions or drain.id in model.reactions:raise ValueError('Task identity collision')
        model.add_reactions([task,drain])
    ids=[reaction.id for reaction in model.reactions];rows=[m.id for m in model.metabolites]
    operator=from_csr(create_stoichiometric_matrix(model,array_type='lil').tocsr(),
        [reaction.bounds for reaction in model.reactions],rows,ids)
    constraints=verify_only_source_linear_constraints(model,operator)
    zero,peak=[],[]
    for i in range(4):
        with np.load(RUN/('Human2_Ham_QC_endpoint_'+str(i)+'.npz'),allow_pickle=False) as saved:
            if saved['ids'].tolist()!=ids:raise ValueError('Complete saved/native reaction order differs')
            zero.append(saved['zero']);peak.append(saved['peak'])
    vectors=np.asarray(zero+peak,dtype=np.float64)
    allowed=support_union(operator,vectors);projection=restrict_operator(operator,allowed)
    baseline=tuple(F.from_float(float(x)) for x in zero[0])
    baseline_check=verify_flux(operator,baseline,allowed=allowed)
    pairs=tuple((ids.index(a['translation_reaction']),ids.index(a['delivery_reaction'])) for a in audits)
    if any(baseline[j]!=0 for pair in pairs for j in pair):raise ValueError('Common baseline has a birth offset')
    if any(j not in allowed for pair in pairs for j in pair):raise ValueError('An owner coordinate is absent from source support')
    raw=[plan['birth_rate_ceiling_mol_s'][event] for event in EVENTS]
    ceilings=si_ceilings(raw);axis=[]
    for i,event in enumerate(EVENTS):
        full_bounds=axis_bounds(operator,pairs,ceilings,i)
        text=sparse_lp(projection['operator'],bounds=tuple(full_bounds[j] for j in allowed))
        axis.append({'event':event,'axis_index':i,'requested_mmol_gDW_h':str(4*ceilings[i]),
            'source_ceiling_mol_s_binary64_hex':raw[i].hex(),'source_ceiling_mol_s_fraction':str(F.from_float(raw[i])),
            'ceiling_mmol_gDW_h_exact':str(ceilings[i]),'LP_bytes':len(text.encode()),
            'LP_SHA256':hashlib.sha256(text.encode()).hexdigest(),
            'maximum_line_characters':max(map(len,text.splitlines()))})
    forced=[i for i,(lo,hi) in enumerate(operator.bounds) if not lo<=0<=hi]
    report={'created_UTC':datetime.now(timezone.utc).isoformat(),'status':'PREFLIGHT_ONLY_NO_SOURCE_SOLVE',
        'context':'Human2_Ham_QC','accepted_summary_SHA256':SUMMARY_SHA,'input_SHA256':pins,
        'native_rows':len(operator.row_ids),'native_columns':len(ids),
        'full_nonzero_coefficients':sum(map(len,operator.rows)),'full_operator_SHA256':operator_hash(operator),
        'source_constraint_audit':constraints,'medium_opened_count':len(medium),
        'saved_zero_nonzero_counts':[int(np.count_nonzero(x)) for x in zero],
        'saved_peak_nonzero_counts':[int(np.count_nonzero(x)) for x in peak],
        'saved_zeros_identical':all(np.array_equal(zero[0],x) for x in zero),
        'common_baseline_check':baseline_check,'baseline_all_fluxes_zero':not any(baseline),
        'forced_nonzero_native_columns':[ids[i] for i in forced],
        'allowed_columns':len(allowed),'restricted_columns_fixed_zero':len(ids)-len(allowed),
        'allowed_column_indices':list(allowed),'kept_source_rows':list(projection['kept_rows']),
        'dropped_source_rows':len(projection['dropped_rows']),
        'projected_rows':len(projection['operator'].rows),
        'projected_nonzero_coefficients':sum(map(len,projection['operator'].rows)),
        'projected_operator_SHA256':operator_hash(projection['operator']),
        'owner_pairs_full_source_indices':pairs,'owner_events':EVENTS,'axes':axis,
        'total_four_LP_bytes':sum(x['LP_bytes'] for x in axis),'LP_files_persisted':False,
        'sparse_matrix_only':True,'saved_peaks_claimed_exact_feasible':False,
        'native_source_LP_calls':calls['optimizer_calls'],'task_builder_calls':calls['task_builder_calls'],
        'capacity_maximization_or_physiology_claim':False,
        'frozen_exact_lp_core_changed':False,'wall_seconds':time.monotonic()-started}
    draft={'schema':'vhcell.four_owner_exact_axis_feasibility.draft.v1','status':'DRAFT_ROOT_REVIEW_REQUIRED',
        'source_context':'Human2_Ham_QC','preflight':str(args.output),'preflight_code_SHA256':digest(__file__),
        'input_SHA256':pins,'events':EVENTS,'axes':axis,'dry_mass_g_exact':'1/10000000000',
        'mol_s_to_mmol_h_factor_exact':3600000,'source_ceiling_interpretation':'Accepted binary64 as_integer_ratio, followed by exact SI transformation',
        'objective':'zero; feasible points only','support':'Every saved zero/peak nonzero plus all forced nonzero-bound columns; outside fixed exactly0',
        'full_source_validation_required':'Lift each point and verify EVERY full source row/bound and literal outside/cross-owner zero; do not rely only on reduced LP or source floats',
        'rectangle_proof':'With common zero-event f0 and feasible axisfi at4Bi, weightsqi/(4Bi) plus1-sum(weights) onf0 cover independent0<=qi<=Bi.',
        'infeasibility_scope':'A restricted-support failure is not full-model infeasibility',
        'maximum_artifact_bytes':4*1024**2,'CPU_count':1,'maximum_seconds':300,
        'budget_phase':'PENDING_EXPLICIT_ROOT_PHASE_AFTER_PREFLIGHT_COUNTS',
        'source_solver_call_authorized':False,'output_DRAFT_only':True}
    authenticate()
    payload=json.dumps(report,indent=2,allow_nan=False)+'\n';draft_payload=json.dumps(draft,indent=2,allow_nan=False)+'\n'
    additional=len(payload.encode())+len(draft_payload.encode())
    if (sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+additional+4*1024**2>=1024**3
            or shutil.disk_usage(ROOT).free-additional<=1024**3):raise RuntimeError('Preflight metadata/current-phase budget failed')
    with args.output.open('x') as handle:handle.write(payload)
    with args.draft.open('x') as handle:handle.write(draft_payload)
    print(json.dumps({key:report[key] for key in ['status','native_rows','native_columns','allowed_columns',
        'projected_rows','projected_nonzero_coefficients','total_four_LP_bytes','baseline_all_fluxes_zero','native_source_LP_calls','wall_seconds']}))


if __name__=='__main__':main()
