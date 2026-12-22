#!/usr/bin/env python3
"""Registered observation-only PTEN/DUSP6 birth events on one native trajectory."""

import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time

import libsbml
import numpy as np
import roadrunner

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vhcell.expression_events import BirthEvent,NativeBirthEvents,simulate_birth_events
from vhcell.signaling import LIGANDS
from audit_pten_transcription import rna_trajectory

PLAN_SHA256='1e85dc04c93d2c5b6a660a55123143c17bec6ef8e9479de9343edaed42ba6e43'
EVENTS=(BirthEvent('PTEN_RNA','vTC102','m_PTEN'),BirthEvent('PTEN_protein','vTL102','PTEN'),
        BirthEvent('DUSP6_RNA','vTC92','m_DUSP6'),BirthEvent('DUSP6_protein','vTL92','MKP3'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def symbols(node):
    if node is None:return set()
    found={node.getName()} if node.isName() else set()
    for index in range(node.getNumChildren()):found.update(symbols(node.getChild(index)))
    return found


def induced_off_candidate(source):
    document=libsbml.readSBMLFromString(source);model=document.getModel()
    if model is None or any(document.getError(i).getSeverity()>=libsbml.LIBSBML_SEV_ERROR for i in range(document.getNumErrors())):
        raise ValueError('Unreadable source')
    if model.getNumRules() or model.getNumEvents() or model.getNumInitialAssignments() or model.getNumFunctionDefinitions():
        raise ValueError('Hidden dependencies/writes are outside this control')
    reaction_ids={rx.getId() for rx in model.getListOfReactions()}
    for rx in model.getListOfReactions():
        law=rx.getKineticLaw()
        if law is None:raise ValueError('Missing kinetic law')
        if symbols(law.getMath()) & reaction_ids:raise ValueError('Reaction-rate symbols are unsupported hidden dependencies')
        local=list(law.getListOfLocalParameters())+list(law.getListOfParameters())
        if any(item.getId() in {'k2812_1','k2812_2'} for item in local):
            raise ValueError('Reaction-local coefficients cannot shadow the global control/basal values')
    basal,beta=[model.getParameter(name) for name in ['k2812_1','k2812_2']]
    if any(p is None or not p.getConstant() or not np.isfinite(p.getValue()) or p.getValue()<=0 for p in [basal,beta]):
        raise ValueError('Positive constant basal/induced coefficients required')
    usage=[rx.getId() for rx in model.getListOfReactions() if 'k2812_2' in symbols(rx.getKineticLaw().getMath())]
    rx=model.getReaction('vTC92')
    if (usage!=['vTC92'] or rx.getNumReactants() or rx.getNumProducts()!=1
            or rx.getProduct(0).getSpecies()!='m_DUSP6' or rx.getProduct(0).getStoichiometry()!=1):
        raise ValueError('Induced coefficient requires one exact RNA-birth owner')
    normalized=libsbml.writeSBMLToString(document);original=beta.getValue();basal_value=basal.getValue()
    beta.setValue(0);candidate=libsbml.writeSBMLToString(document)
    restored=libsbml.readSBMLFromString(candidate);restored.getModel().getParameter('k2812_2').setValue(original)
    if libsbml.writeSBMLToString(restored)!=normalized:raise ValueError('Unintended structural change')
    return candidate,{'parameter':'k2812_2','parameter_usage':usage,'old_induced_coefficient':original,
        'new_induced_coefficient':0.,'basal_coefficient_preserved':basal_value,'all_other_structure_preserved':True,
        'initial_states_and_model_id_preserved':True,'candidate_sha256':hashlib.sha256(candidate.encode()).hexdigest()}


def convergence(left,right):
    count=len(left['events'])
    if (left['species']!=right['species'] or left['events']!=right['events']
            or not np.array_equal(left['times'],right['times'])
            or left['native_concentrations'].shape!=right['native_concentrations'].shape
            or left['cumulative_birth_mol'].shape!=right['cumulative_birth_mol'].shape
            or left['cumulative_birth_mol'].shape!=(len(left['times']),count)):
        raise ValueError('Convergence requires matching times, state and event identities/shapes')
    a,b=left['native_concentrations'][:,:-count],right['native_concentrations'][:,:-count]
    states=float(np.max(abs(a-b)/(1e-6+.005*np.maximum(abs(a),abs(b)))))
    a,b=left['cumulative_birth_mol'],right['cumulative_birth_mol']
    per_event=np.max(abs(a-b)/(1e-26+1e-5*np.maximum(abs(a),abs(b))),axis=0)
    return {'all_state_maximum_normalized_error':states,'cumulative_maximum_normalized_error':float(max(per_event)),
            'per_event_cumulative_maximum_normalized_error':{event.name:float(error) for event,error in zip(left['events'],per_event)}}


def closed_RNA(model,gene,prefix,decay,on,off,times):
    value=lambda name:model.getParameter(name).getValue()
    active=model.getSpecies('ag_'+gene).getInitialConcentration()
    return rna_trajectory(times,total=active+model.getSpecies('ig_'+gene).getInitialConcentration(),active0=active,
        on=value(on),off=value(off),volume=model.getCompartment('Cytoplasm').getSize(),
        transcription=value(prefix+'_1'),degradation=value(decay),rna0=model.getSpecies('m_'+gene).getInitialConcentration())


def source_rate_replay_error(rates,replayed):
    # The runtime replay is a list of named-reaction vectors. Normalize once
    # before both subtraction and the denominator; disallow silent broadcasting.
    rates=np.asarray(rates,dtype=float)
    replayed=np.asarray(replayed,dtype=float)
    if (rates.ndim!=2 or replayed.shape!=rates.shape or not rates.size
            or not np.all(np.isfinite(rates)) or not np.all(np.isfinite(replayed))):
        raise ValueError('Finite nonempty matching rate matrices are required')
    return float(np.max(np.abs(rates-replayed)/(1e-40+1e-12*np.maximum(np.abs(rates),np.abs(replayed)))))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    plan_path=ROOT/'models/dusp6_expression_protocol_v2.json'
    if digest(plan_path)!=PLAN_SHA256:raise ValueError('Registered protocol changed')
    plan=json.loads(plan_path.read_text())
    frozen={}
    for name,expected in plan['input_and_code_sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError('Pinned source/code/reference changed: '+name)
        frozen[name]=expected
    frozen[str(plan_path.relative_to(ROOT))]=PLAN_SHA256
    frozen[str(Path(__file__).resolve().relative_to(ROOT))]=digest(__file__)
    if [asdict(event) for event in EVENTS]!=plan['events']:raise ValueError('Event contract changed')
    project_before=sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free_before=shutil.disk_usage(ROOT).free
    if project_before+plan['maximum_output_bytes']>=1024**3 or free_before-plan['maximum_output_bytes']<=1024**3:
        raise RuntimeError('Preserve project/free-disk budgets')
    native=(ROOT/plan['native_model_path']).read_text();candidate,proof=induced_off_candidate(native)
    if proof['candidate_sha256']!=plan['candidate_sha256']:raise ValueError('Candidate differs from registration')
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();candidate_path=args.output/'SPARCED_DUSP6_induced_component_off.xml'
    with candidate_path.open('x') as handle:handle.write(candidate)
    (args.output/'manifest.json').write_text(json.dumps({'plan_sha256':PLAN_SHA256,'frozen_source_and_code_sha256':frozen,
        'candidate':proof,'resources_before':{'project_bytes':project_before,'free_disk_bytes':free_before}},indent=2)+'\n')
    document=libsbml.readSBMLFromString(native);model=document.getModel()
    times=np.linspace(0,plan['duration_seconds'],plan['recorded_times'])
    expected_pten=closed_RNA(model,'PTEN','k2822','k2963','k2540','k2681',times)
    expected_basal=closed_RNA(model,'DUSP6','k2812','k2953','k2530','k2671',times)
    traces,checks={},{}
    for condition in plan['conditions']:
        name=condition['name'];source=native if condition['model']=='native' else candidate
        ligands={key:condition['EGF_initial_nM'] if key=='E' else 0 for key in LIGANDS}
        print('Integrating registered four-event source condition:',name,flush=True)
        observer=NativeBirthEvents(source,ligands,EVENTS)
        native_initial=observer.base(0,observer.initial_state[:-len(EVENTS)])
        if not np.array_equal(observer(0,observer.initial_state)[:-len(EVENTS)],native_initial):
            raise ValueError('An observer changed a native derivative row')
        trace=simulate_birth_events(source,ligands,times,EVENTS,rtol=condition['rtol'])
        if trace['events']!=EVENTS or not np.array_equal(trace['times'],times):raise ValueError('Event/time identities changed')
        concentrations=trace['native_concentrations'];cumulative=trace['cumulative_birth_mol'];rates=trace['birth_rate_mol_s']
        count=len(EVENTS);volume=trace['volume_litre'];names=trace['species']
        if rates.shape!=(len(times),count) or cumulative.shape!=rates.shape:raise ValueError('Incomplete event matrices')
        if not np.allclose(concentrations[:,-count:]*volume*1e-9,cumulative,rtol=1e-13,atol=0):
            raise ValueError('Counter amount map disagrees with retained coordinates')
        if np.any(concentrations[:,names.index('EIF4E')]<0):raise ValueError('Physical-domain protein bounds need nonnegative EIF4E')
        # A second engine independently replays named reaction extents from the
        # full retained native state. It performs no trajectory integration.
        rr=roadrunner.RoadRunner(source);ids=list(rr.model.getFloatingSpeciesIds())
        indices=[names.index(key) for key in ids];reaction_ids=list(rr.model.getReactionIds())
        rate_indices=[reaction_ids.index(event.reaction) for event in EVENTS];replayed=[]
        for t,state in zip(times,concentrations):
            rr.model.setTime(float(t));rr.model.setFloatingSpeciesConcentrations(state[indices])
            replayed.append(np.asarray(rr.model.getReactionRates(),float)[rate_indices]*1e-9)
        rate_error=source_rate_replay_error(rates,replayed)
        rate_bounds=np.asarray([plan['birth_rate_ceiling_mol_s'][event.name] for event in EVENTS])
        rate_bound_error=float(np.max(np.maximum(0,rates-rate_bounds)/(1e-30+1e-6*rate_bounds)))
        integral_bound_error=float(np.max(np.maximum(0,cumulative-times[:,None]*rate_bounds)/(1e-26+1e-6*times[:,None]*rate_bounds)))
        pten_RNA=concentrations[:,names.index('m_PTEN')]
        pten_RNA_error=float(np.max(abs(pten_RNA-expected_pten['rna_nM'])/(1e-12+1e-6*abs(expected_pten['rna_nM']))))
        pten_counter_error=float(np.max(abs(cumulative[:,0]-expected_pten['gross_rna_birth_mol'])/(1e-26+1e-6*expected_pten['gross_rna_birth_mol'])))
        selected={'source_rate_replay_maximum_normalized_error':rate_error,'rate_ceiling_maximum_normalized_violation':rate_bound_error,
            'integral_ceiling_maximum_normalized_violation':integral_bound_error,'PTEN_RNA_analytic_state_error':pten_RNA_error,
            'PTEN_RNA_analytic_counter_error':pten_counter_error,'initial_native_derivatives_bitwise_unchanged':True,
            'minimum_native_concentration_nM':float(np.min(concentrations[:,:-count])),
            'counter_amount_map_relative_tolerance':1e-13,'nfev':trace['nfev'],'njev':trace['njev'],'nlu':trace['nlu'],
            'initial_and_final_ligand_E_nM':[float(concentrations[0,names.index('E')]),float(concentrations[-1,names.index('E')])],
            'events':{event.name:{'initial_rate_mol_s':float(rates[0,j]),'final_rate_mol_s':float(rates[-1,j]),
                'minimum_rate_mol_s':float(min(rates[:,j])),'maximum_rate_mol_s':float(max(rates[:,j])),
                'cumulative_birth_mol':float(cumulative[-1,j])} for j,event in enumerate(EVENTS)}}
        acceptance=[rate_error,rate_bound_error,integral_bound_error,pten_RNA_error,pten_counter_error]
        if condition['model']=='induced_off':
            RNA=concentrations[:,names.index('m_DUSP6')]
            RNA_error=float(np.max(abs(RNA-expected_basal['rna_nM'])/(1e-12+1e-6*abs(expected_basal['rna_nM']))))
            counter_error=float(np.max(abs(cumulative[:,2]-expected_basal['gross_rna_birth_mol'])/(1e-26+1e-6*expected_basal['gross_rna_birth_mol'])))
            selected['DUSP6_basal_RNA_analytic_state_error']=RNA_error;selected['DUSP6_basal_RNA_analytic_counter_error']=counter_error
            acceptance.extend([RNA_error,counter_error])
            if np.any(rates[:,2]<=0) or cumulative[-1,2]<=0:raise ValueError('Induced-component-off lost basal RNA births')
        if max(acceptance)>1:raise ValueError('Frozen source-replay/analytic/bound criterion failed')
        np.savez_compressed(args.output/(name+'.npz'),times=times,species=np.asarray(names),
            concentrations=concentrations,event_names=np.asarray([event.name for event in EVENTS]),
            event_reactions=np.asarray([event.reaction for event in EVENTS]),event_products=np.asarray([event.product for event in EVENTS]),
            cumulative_birth_mol=cumulative,birth_rate_mol_s=rates)
        traces[name]=trace;checks[name]=selected;print('Saved:',name,flush=True)
    numerical=convergence(traces['EGF_1nM'],traces['EGF_1nM_tight'])
    if max(numerical['all_state_maximum_normalized_error'],numerical['cumulative_maximum_normalized_error'])>1:
        raise ValueError('Four-event state/counter convergence failed')
    legacy={}
    for name in ['no_EGF','EGF_1nM','EGF_1nM_tight']:
        path=ROOT/'runs/pten_coupling_v2'/(name+'.npz')
        if digest(path)!=plan['legacy_native_trace_sha256'][name]:raise ValueError('Accepted native reference changed')
        with np.load(path,allow_pickle=False) as reference:
            trace=traces[name];native_names=trace['species'][:-len(EVENTS)];old_names=reference['species'].tolist()
            if not np.array_equal(reference['times'],times) or set(native_names)!=set(old_names[:-1]):
                raise ValueError('Accepted reference state/time contract differs')
            old=reference['concentrations'][:,[old_names.index(key) for key in native_names]];new=trace['native_concentrations'][:,:-len(EVENTS)]
            state_error=float(np.max(abs(new-old)/(1e-6+.005*np.maximum(abs(new),abs(old)))))
            old_counter=reference['cumulative_birth_mol'];new_counter=trace['cumulative_birth_mol'][:,1]
            counter_error=float(np.max(abs(new_counter-old_counter)/(1e-26+1e-5*np.maximum(abs(new_counter),abs(old_counter)))))
            legacy[name]={'all_state_maximum_normalized_error':state_error,'PTEN_protein_counter_maximum_normalized_error':counter_error}
            if max(state_error,counter_error)>1:raise ValueError('Observation-only trace differs from accepted native reference')
    native_RNA=traces['EGF_1nM']['cumulative_birth_mol'][:,2];basal_RNA=traces['EGF_1nM_DUSP6_induced_off']['cumulative_birth_mol'][:,2]
    induction_violation=float(np.max(np.maximum(0,basal_RNA-native_RNA)/(1e-26+1e-6*np.maximum(abs(native_RNA),abs(basal_RNA)))))
    if induction_violation>1:raise ValueError('Nonnegative induced RNA component failed its source comparison')
    if any(digest(ROOT/path)!=sha for path,sha in frozen.items()) or digest(candidate_path)!=plan['candidate_sha256']:
        raise ValueError('A source/reference/module/candidate changed during the run')
    artifact_sha={path.name:digest(path) for path in args.output.iterdir() if path.is_file()}
    output_bytes=sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file())
    project_after=sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    if output_bytes+32768>plan['maximum_output_bytes'] or project_after+32768>=1024**3 or shutil.disk_usage(ROOT).free<=1024**3:
        raise RuntimeError('Final output/project/free-disk budget failed')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':PLAN_SHA256,'protocol':plan,
        'candidate_proof':proof,'source_and_code_sha256':frozen,'source_reference_code_candidate_unchanged':True,
        'conditions':checks,'numerical_convergence':numerical,'legacy_observation_only_comparison':legacy,
        'nonnegative_induced_RNA_comparison_maximum_normalized_violation':induction_violation,
        'artifact_sha256':artifact_sha,'output_bytes_before_summary':output_bytes,'project_bytes_before_summary':project_after,
        'free_disk_bytes_before_summary':shutil.disk_usage(ROOT).free,'CPU_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        'environment':{key:importlib.metadata.version(key) for key in ['numpy','scipy','python-libsbml','libroadrunner']},
        'wall_seconds':time.monotonic()-start,'passed':True,'metabolic_allocation_solved':False,
        'experimental_validation':False,'source_cell_isoform_inferred':False,
        'limitations':['Native vP67 is MKP3-independent; no complete DUSP6 dual-phosphatase feedback claim.',
            'Native cytoplasmic RNA births are lumped availability events; RNA/protein processing and physical resource feedback are not added.',
            'Reference full-RNA-body/full-ORF assignments are explicit cost hypotheses; no matched cell-specific isoform evidence.']}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'output':str(args.output),'wall_seconds':result['wall_seconds'],
        'cumulative_birth_mol':{key:{name:value['cumulative_birth_mol'] for name,value in item['events'].items()} for key,item in checks.items()},
        'convergence':numerical},indent=2),flush=True)


if __name__=='__main__':main()
