#!/usr/bin/env python3
"""Additional one-way DUSP6 demand on the explicit minute-reference model.

Metadata preparation does not open parent arrays or evaluate kinetic defaults.
Actual execution requires a root-owned frozen profile and admitted source data.
"""

import ast
import base64
import csv
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import stat
import struct
import sys
import time
from types import SimpleNamespace
import zipfile
import zlib


ROOT=Path(__file__).resolve().parents[1]
PHASE='dusp6_continuous_metabolism_v1'
SELF='scripts/run_dusp6_continuous_metabolism_v1.py'
AUTHOR_FILES=(SELF,'tests/test_dusp6_continuous_metabolism_v1.py','docs/DUSP6_CONTINUOUS_METABOLISM_V1_PLAN.md')
SAVED_PRODUCER='code_history/review_dusp6_continuous_metabolism_saved_v1.py'
SAVED_TEST='tests/test_dusp6_continuous_metabolism_saved_v1.py'
ROOT_PRODUCER='code_history/review_dusp6_continuous_metabolism_root_v1.py'
DRAFT='models/dusp6_continuous_metabolism_draft_v1.json'
FINAL='models/dusp6_continuous_metabolism_v1.json'
PEER_REVIEW='results/dusp6_continuous_metabolism_prelaunch_v1.json'
ROOT_REVIEW='results/dusp6_continuous_metabolism_root_v1.json'
RESULT='results/dusp6_continuous_metabolism_v1.json'
SAVED_REVIEW='results/dusp6_continuous_metabolism_saved_review_v1.json'
FINDINGS='docs/DUSP6_CONTINUOUS_METABOLISM_V1_FINDINGS.md'
CLOSURE='results/dusp6_continuous_metabolism_preservation_v1.json'
RAW='runs/dusp6_continuous_metabolism_v1/raw.npz'
LOG='runs/dusp6_continuous_metabolism_v1.log'
EXIT='runs/dusp6_continuous_metabolism_v1_exit.json'
PHASE_FILES=(*AUTHOR_FILES,SAVED_PRODUCER,SAVED_TEST,ROOT_PRODUCER,DRAFT,FINAL,PEER_REVIEW,
    ROOT_REVIEW,RESULT,SAVED_REVIEW,FINDINGS,CLOSURE,RAW,LOG,EXIT)
POLICY='results/resource_budget_phase_v128.json'
CORE='src/vhcell/glycolysis_minute_reference_v1.py'
HELPER='scripts/run_glycolysis_minute_reference_v1.py'
RECIPE_HELPER='scripts/run_dusp6_signal_demand_replay_v1.py'
FORCING='src/vhcell/projected_birth_forcing.py'
BIO='src/vhcell/biosynthesis.py'
REFERENCE='models/four_gene_resources_v1.json'
CHARGERS='results/first_coupling_trna_producers.json'
VOLUME_SOURCE='results/pten_pool_audit_v1.json'
ENVIRONMENT='results/ampk_cpu_runtime_metadata_v2.json'
OVERLAY='results/ampk_cpu_runtime_solver_overlay_v1.json'
SOURCE_CASES=('no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight')
SOURCE_SECONDS=(0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.)
ACCURACIES=('coarse','fine')
TARGET_VOLUME=5.25e-12
SOURCE_RUN='runs/native_dusp6_dense_source_v1'
SOURCE_METADATA=SOURCE_RUN+'/metadata.json'
SOURCE_CHECKPOINTS=SOURCE_RUN+'/checkpoints.npz'
SOURCE_STREAMS=tuple(SOURCE_RUN+'/'+case+'.bdf' for case in SOURCE_CASES)
SOURCE_ARTIFACTS=(*SOURCE_STREAMS,SOURCE_CHECKPOINTS,SOURCE_METADATA)
# Future evidence paths are pinned by root only after admission succeeds. No
# source artifact is part of the metadata-only public input authentication walk.
SOURCE_ADMISSION='results/native_dusp6_dense_source_saved_review_v1d.json'
SOURCE_ADMISSION_PLAN='models/native_dusp6_dense_source_saved_v1d.json'
SOURCE_ADMISSION_MONITOR='runs/native_dusp6_dense_source_saved_v1d_exit.json'
SOURCE_ADMISSION_CLOSURE='results/native_dusp6_dense_source_saved_preservation_v1d.json'
SOURCE_RESULT='results/native_dusp6_dense_source_v1.json'
SOURCE_FINAL='models/native_dusp6_dense_source_v1.json'
SOURCE_CLOSURE='results/native_dusp6_dense_source_preservation_v1.json'
SOURCE_PUBLIC=(SOURCE_ADMISSION_PLAN,SOURCE_ADMISSION,SOURCE_ADMISSION_MONITOR,
    SOURCE_ADMISSION_CLOSURE,SOURCE_RESULT,SOURCE_FINAL,SOURCE_CLOSURE)
FIXED_PINS={
    POLICY:'7e02cb9acffd13e5fd1b3f6a65e41655eb4be2de70c029b08dcf127fbe0ab460',
    CORE:'a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653',
    HELPER:'c55c71c59e61746f959bd4203ee724168d1e7dda82e0d465862f6ab5e2c9ee9a',
    RECIPE_HELPER:'e3a3c7a5938a812377da7f20b5957c0d33294b73f841ea1c0d3f067ad63424fa',
    FORCING:'019477f18eb20b6ca8ce1025f23cad06ec326cafb5fd408cf9b29fef6ff69afb',
    BIO:'b2b2b0fb1cab21fd2621cb0aec9994aea62a806641e6b97ac891ed49e3363664',
    REFERENCE:'828d34e2f994a63d310d11943ebdcda889c2839c5b12f49da76097b292a3dcb1',
    CHARGERS:'9ee48d04df302112c725c371950883b09c78987d07c45b4385c9086004ad028f',
    VOLUME_SOURCE:'a905d90bdc80ed25274727b51cb192bdeb24b952a611adbdd9edd5398692b691',
    ENVIRONMENT:'f33af6b28dff43ad82930053eeed04459180a6ecd7216f9857a2f54ace176e67',
    OVERLAY:'7863f5cbe721811bcbbf10f981acb7f3a2b774cc0f60de52529b75726208ff9c',
    'requirements.lock.txt':'094803b638d67ff6f87d61eaf86d5785fd2d35d2582f1fbd7aa300145a355f14',
    'scripts/run_python.py':'a312ad7d1c7007674ed77b3566881ad4ece5d87fc52a43ceec45ea78bc037372',
    # Direct bindings for the independent saved replay, not author imports.
    'code_history/review_glycolysis_minute_saved_v1.py':'5650556b303fabd9088208899f9576bff2de70d6638174b1606c4e6f21d214c7',
    'code_history/review_pten_amount_impulse_saved_v1.py':'083a06e37b96c3179d2ff937d52ced95905846de20456e24b16ac8331e398890',
    'data/glycolysis_v0_7_6/src/enzyme_rates.jl':'743581f2836471986243a81cfeaea5a40642d7a872106da2375b96399df4996b',
    'data/glycolysis_v0_7_6/src/model_parameters.jl':'1bb7ed565d75ab026b03b359b9b09ef19259bdf0d07f1dad4d3ac100e962546c',
    'data/glycolysis_v0_7_6/src/ODEs.jl':'0379437469a3bdd9dcf2a676bba9c0ad592627c8df89bdccea9206574147fc3c',
}
INPUTS=(*FIXED_PINS,*SOURCE_PUBLIC,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,SAVED_TEST)
LIMITS={'CPU_seconds':240,'work_wall_seconds':300,'whole_wall_seconds':330,'RSS_bytes':536870912,
    'CPU_affinity':[0],'core_limit':0,'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944}
PROTOCOL={'method':'BDF','first_step_minutes':1e-8,'baseline_minutes':100.,'baseline_points':20,
    'source_times_seconds':list(SOURCE_SECONDS),'metabolic_times_minutes':[value/60 for value in SOURCE_SECONDS],
    'solves':12,'complete_records':140,'states':29,'rates':17,
    'tolerances':{'coarse':{'rtol':1e-10,'atol_M':1e-13},'fine':{'rtol':1e-12,'atol_M':1e-15}},
    'meter_atol_mol':1e-32,'internal_auxiliary_domain':'finite_only_no_feedback',
    'initial_carryover':'binary64_bits_from_own_baseline',
    'returned_auxiliary_domain':'finite_nonnegative','core_domain':'unchanged_strict_nonnegative_27',
    'negative_Newton_trial_means':'numerical_domain_abort_not_inferred_starvation',
    'source_curve':'actual_retained_two_row_BDF_right_knot_ownership_no_sparse_interpolation'}
CRITERIA={'state_absolute_M':1e-10,'state_relative':1e-5,'rate_absolute_M_per_min':1e-9,
    'rate_relative':1e-4,'pool_absolute_M':1e-10,'pool_relative':1e-7,
    'meter_absolute_mol':1e-26,'meter_relative':1e-5,
    'meter_source_comparisons':['interval_increments','cumulative_left_fold_from_zero'],
    'source_precision_comparisons':'separate_diagnostics_not_metabolic_precision_gate'}
FORMAL_P={'ATP':3,'ADP':2,'AMP':1,'Phosphate':1,'NTP':3,'NDP':2,'Phosphocreatine':1,
    'G6P':1,'F6P':1,'F16BP':2,'GAP':1,'DHAP':1,'BPG':2,'ThreePG':1,'TwoPG':1,'PEP':1,
    'F26BP':2,'NAD':2,'NADH':2,'PPi_accounting':2}
ROLE_STATES={'ATP':'ATP','AMP':'AMP','PPi':'PPi_accounting','GTP':'NTP','GDP':'NDP','Pi':'Phosphate'}
ROLE_VECTOR={'ATP':-381,'AMP':381,'PPi':381,'GTP':-760,'GDP':760,'Pi':760}
AA='ACDEFGHIKLMNPQRSTVWY'
RAW_BOUNDS={'maximum_bytes':262144,'complete_members':51,'recipe_bytes':65536,
    'source_request_bytes':16384,'per_NPY_bytes':131072,'total_expanded_bytes':196608}


def need(condition,code):
    if not condition: raise ValueError(code)


def encoded(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): checksum.update(block)
    return checksum.hexdigest()


def read(name):
    path=ROOT/name;item=path.lstat()
    need(stat.S_ISREG(item.st_mode) and not path.is_symlink() and path.resolve()==path
        and item.st_nlink==1 and item.st_size<=1048576,'BOUNDED_REGULAR_JSON_BEFORE_READ')
    return strict_json(path.read_bytes())


def public_identity(name,expected):
    path=ROOT/name
    need(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts
        and path.resolve()==path and not path.is_symlink() and path.is_file()
        and digest(path)==expected,'PUBLIC_PIN:'+name)


def segment_labels():
    return tuple(accuracy+'_'+case for accuracy in ACCURACIES for case in ('baseline','zero',*SOURCE_CASES))


def raw_names():
    return ('initial','shared_recipe','source_request',*(label+'_'+field
        for label in segment_labels() for field in ('times','states','rates','q')))


def finite_rate(value):
    need(type(value) is float and math.isfinite(value) and value>=0,'FINITE_NONNEGATIVE_SOURCE_Q')
    return value


def continuous_rhs(core,parameters,curve,*,volume):
    """Pure callback: common-vector forcing, with no callback stock mutation.

    PPi and the mol meter do not feed back. Finite negative internal Newton
    trials for these auxiliaries are permitted; returned states are nonnegative.
    The original strict 27-coordinate core domain remains unchanged.
    """
    need(type(volume) is float and math.isfinite(volume) and volume>0,'TARGET_VOLUME_DOMAIN')
    indices={name:index for index,name in enumerate(core.STATE_NAMES)}
    need(len(indices)==27 and all(ROLE_STATES[role] in indices for role in ROLE_STATES if role!='PPi'),
        'EXACT_CORE_CURRENCY_COORDINATES')
    def derivative(time_minute,values):
        need(getattr(values,'shape',None)==(29,) and str(getattr(values,'dtype',None))=='float64'
            and all(math.isfinite(float(v)) for v in values),'FINITE_29_COORDINATES')
        state={name:float(values[index]) for name,index in indices.items()}
        base=core.rhs_minutes(state,parameters)
        q=finite_rate(curve(float(time_minute)*60.))
        if q>0:need(state['ATP']>0 and state['NTP']>0,'UNSUPPORTED_FUNDED_DOMAIN')
        rate=60.*q/volume;need(math.isfinite(rate),'FINITE_CONCENTRATION_FORCING')
        answer=[float(base[name]) for name in core.STATE_NAMES]+[0.,60.*q]
        if q>0:
            for role,coefficient in ROLE_VECTOR.items():
                index=27 if role=='PPi' else indices[ROLE_STATES[role]]
                answer[index]+=coefficient*rate
        need(all(math.isfinite(value) for value in answer),'FINITE_COUPLED_DERIVATIVE')
        return answer
    return derivative


def formal_phosphate_change(names,changes):
    return math.fsum(FORMAL_P.get(name,0)*float(value)
        for name,value in zip((*names,'PPi_accounting'),changes))


def solve_segment(np,solve,core,parameters,initial,label,grid,tolerance,curve,volume,journal,records):
    record={'label':label,'solver_returned':False,'rate_columns':0,'q_columns':0}
    records.append(record)
    result=solve(continuous_rhs(core,parameters,curve,volume=volume),(0.,float(grid[-1])),
        np.asarray(initial,dtype=np.float64).copy(),method='BDF',first_step=1e-8,t_eval=grid,**tolerance)
    record.update(solver_returned=True,solver={'success':bool(result.success),'message':str(result.message)[:240],
        'nfev':int(result.nfev),'njev':int(result.njev),'nlu':int(result.nlu)})
    # Preserve all exposed returns BEFORE shape, domain, completeness or rate
    # checks. A solve_ivp exception exposes no internal partial solution here.
    journal.append({label+'_times':np.asarray(result.t),label+'_states':np.asarray(result.y)})
    rate_columns=[];q_columns=[];failures=[]
    values=np.asarray(result.y);times=np.asarray(result.t)
    if values.ndim==2 and values.shape[0]==29:
        for column in values.T:
            try:
                row=core.rates({name:float(v) for name,v in zip(core.STATE_NAMES,column[:27])},parameters)
                rate_columns.append([row[name] for name in core.RATE_NAMES])
            except Exception as error:failures.append(error);break
    else:failures.append(ValueError('RETURNED_STATE_SHAPE'))
    if times.ndim==1:
        for point in times:
            try:q_columns.append(finite_rate(curve(float(point)*60.)))
            except Exception as error:failures.append(error);break
    else:failures.append(ValueError('RETURNED_TIME_SHAPE'))
    journal.append({label+'_rates':np.asarray(rate_columns,dtype=np.float64).T
        if rate_columns else np.empty((17,0),dtype=np.float64),
        label+'_q':np.asarray(q_columns,dtype=np.float64).reshape(1,-1)})
    record.update(state_shape=list(values.shape),rate_columns=len(rate_columns),q_columns=len(q_columns))
    if failures:raise failures[0]
    need(result.success and values.dtype==np.dtype('float64') and values.shape==(29,len(grid))
        and times.dtype==np.dtype('float64') and np.array_equal(times,grid)
        and np.isfinite(values).all() and (values>=0).all(),'SOLVER_OR_PHYSICAL_RETURNED_DOMAIN:'+label)
    need(np.array_equal(values[:,0].view(np.uint64),np.asarray(initial,dtype=np.float64).view(np.uint64)),
        'OWN_BASELINE_EXACT_CARRY:'+label)
    need(len(rate_columns)==len(q_columns)==len(grid) and np.isfinite(rate_columns).all(),
        'COMPLETE_FINITE_RETURNED_OBSERVATIONS')
    for column,q in zip(values.T,q_columns):
        if q>0:need(column[core.STATE_NAMES.index('ATP')]>0 and column[core.STATE_NAMES.index('NTP')]>0,
            'UNSUPPORTED_FUNDED_RETURNED_STATE')
    result.observed_rates=np.asarray(rate_columns,dtype=np.float64).T
    result.observed_q=np.asarray(q_columns,dtype=np.float64)
    return result


def execute(np,solve,core,journal,record,source,*,volume):
    parameters=core.nominal_parameters();native=core.nominal_initial_state()
    initial=np.asarray([native[name] for name in core.STATE_NAMES]+[0.,0.],dtype=np.float64)
    journal.append({'initial':initial});traces={};zero=lambda time:0.
    for accuracy in ACCURACIES:
        item=PROTOCOL['tolerances'][accuracy]
        tolerance={'rtol':item['rtol'],'atol':np.asarray([item['atol_M']]*28+[1e-32])}
        label=accuracy+'_baseline';grid=np.r_[0.,np.geomspace(1e-5,100.,19)]
        baseline=solve_segment(np,solve,core,parameters,initial,label,grid,tolerance,zero,volume,journal,record['segments'])
        traces[label]=baseline;carry=baseline.y[:,-1].copy()
        need(carry[27]==carry[28]==0.,'ZERO_BASELINE_AUXILIARIES')
        for case in ('zero',*SOURCE_CASES):
            label=accuracy+'_'+case;curve=zero if case=='zero' else source.curves[case]
            traces[label]=solve_segment(np,solve,core,parameters,carry,label,np.asarray(SOURCE_SECONDS)/60.,
                tolerance,curve,volume,journal,record['segments'])
    return traces,initial,parameters


def scaled_error(np,first,second,absolute,relative):
    left=np.asarray(first);right=np.asarray(second)
    need(left.shape==right.shape and np.isfinite(left).all() and np.isfinite(right).all(),'COMPARISON_DOMAIN')
    return float(np.max(np.abs(left-right)/(absolute+relative*np.maximum(np.abs(left),np.abs(right)))))


def assess(np,core,traces,initial,source):
    errors={};state_max=rate_max=meter_convergence=0.
    for case in ('baseline','zero',*SOURCE_CASES):
        a=traces['coarse_'+case];b=traces['fine_'+case]
        state=scaled_error(np,a.y[:28],b.y[:28],1e-10,1e-5)
        rates=scaled_error(np,a.observed_rates,b.observed_rates,1e-9,1e-4)
        meter=scaled_error(np,a.y[28],b.y[28],1e-26,1e-5)
        errors[case]={'state':state,'rates':rates,'meter':meter}
        state_max=max(state_max,state);rate_max=max(rate_max,rates);meter_convergence=max(meter_convergence,meter)
    pools=(('ATP','ADP','AMP'),('NAD','NADH'),('NTP','NDP'),('Phosphocreatine','Creatine'))
    names=(*core.STATE_NAMES,'PPi_accounting');pool_max=0.;P_max=0.;quad_max=0.;cumulative_max=0.
    for label,trace in traces.items():
        for pool in pools:
            indices=[core.STATE_NAMES.index(name) for name in pool]
            expected=np.full(trace.y.shape[1],sum(initial[index] for index in indices))
            pool_max=max(pool_max,scaled_error(np,np.sum(trace.y[indices],axis=0),expected,1e-10,1e-7))
        weights=np.asarray([FORMAL_P.get(name,0) for name in names])
        actual=np.sum(weights[:,None]*trace.y[:28],axis=0)
        expected=np.full(trace.y.shape[1],float(np.dot(weights,initial[:28])))
        P_max=max(P_max,scaled_error(np,actual,expected,1e-10,1e-7))
        case=label.split('_',1)[1]
        if case in SOURCE_CASES:
            quad_max=max(quad_max,scaled_error(np,np.diff(trace.y[28]),source.amounts[case],1e-26,1e-5))
            cumulative=[0.]
            for value in source.amounts[case]:cumulative.append(cumulative[-1]+float(value))
            cumulative_max=max(cumulative_max,scaled_error(np,trace.y[28],np.asarray(cumulative),1e-26,1e-5))
        else:need((trace.y[28]==0).all() and (trace.y[27]==0).all(),'ZERO_LOAD_AUXILIARY_CONTROL')
    source_diagnostics={accuracy:{prefix:float(np.max(np.abs(traces[accuracy+'_'+prefix].y[:28]
        -traces[accuracy+'_'+prefix+'_tight'].y[:28]))) for prefix in ('no_EGF','EGF_1nM')}
        for accuracy in ACCURACIES}
    contrasts={};ATP=core.STATE_NAMES.index('ATP')
    for case in SOURCE_CASES:
        coarse=traces['coarse_'+case].y[ATP]-traces['coarse_zero'].y[ATP]
        fine=traces['fine_'+case].y[ATP]-traces['fine_zero'].y[ATP]
        discrepancy=np.abs(fine-coarse)
        same_sign=((coarse>0)&(fine>0))|((coarse<0)&(fine<0))
        resolved=(np.abs(fine)>discrepancy)&same_sign
        contrasts[case]={'coarse_delta_M':coarse.tolist(),'fine_delta_M':fine.tolist(),
            'absolute_contrast_discrepancy_M':discrepancy.tolist(),'empirically_resolved':resolved.tolist(),
            'rule':'abs(fine_delta)>abs(fine_delta-coarse_delta) and same nonzero sign',
            'error_bound_or_required_amplitude_claimed':False}
    return {'passed':max(state_max,rate_max,meter_convergence,pool_max,P_max,quad_max,cumulative_max)<=1,
        'metabolic_precision':errors,'state_max_scaled':state_max,'rate_max_scaled':rate_max,
        'meter_precision_max_scaled':meter_convergence,'four_pool_drift_max_scaled':pool_max,
        'extended_formal_P_drift_max_scaled':P_max,'meter_vs_source_quad_max_scaled':quad_max,
        'meter_cumulative_source_max_scaled':cumulative_max,
        'source_precision_max_absolute_M':source_diagnostics,'source_precision_is_separate':True,
        'ATP_contrasts_vs_own_zero':contrasts}


def project_bound(nonphase,phase,other_reserves,extra=0):
    need(all(type(value) is int and value>=0 for value in (nonphase,phase,other_reserves,extra)), 'BOUND_INPUTS')
    need(phase+extra<=1048576,'PHASE_CAP')
    return nonphase+1048576+other_reserves


def failure_record(error):
    message=str(error)
    return {'type':type(error).__name__[:40],'code':message[:160],
        'complete_message_sha256':hashlib.sha256(message.encode(errors='replace')).hexdigest()}


def bounded_result(report):
    payload=encoded(report)
    if len(payload)<=65536:return payload
    fallback={key:report.get(key) for key in ('protocol_sha256','peer_sha256','metadata_contract_sha256',
        'input_sha256','approval_sha256','source_identity','raw','all_inputs_unchanged_after',
        'source_unchanged_after','libraries_unchanged_after','final_check_failure','elapsed_seconds')}
    fallback.update(schema=PHASE+'_result',passed=False,failure={'code':'RESULT_CAP'},
        pre_publication_failure=report.get('failure'),candidate_bytes=len(payload),
        candidate_sha256=hashlib.sha256(payload).hexdigest())
    result=encoded(fallback);need(len(result)<=65536,'FALSE_RESULT_CAP');return result


def decode_stream(payload,expected_header,Step):
    """Decode only the retained two-row basis after its admission/hash gate."""
    need(type(payload) is bytes and 12<=len(payload)<=2001024 and payload[:8]==b'VHCDBF1\n','STREAM_PREFIX')
    length=struct.unpack('<I',payload[8:12])[0]
    need(2<=length and 12+length<=1024 and 12+length<=len(payload),'STREAM_HEADER_LENGTH')
    header=strict_json(payload[12:12+length])
    need(encoded(header)==encoded(expected_header),'STREAM_HEADER_IDENTITY')
    records=payload[12+length:]
    need(len(records)>0 and len(records)%200==0 and len(records)//200<=10000,'STREAM_COMPLETE_RECORDS')
    last=0.;steps=[]
    for offset in range(0,len(records),200):
        block=records[offset:offset+200]
        need(zlib.crc32(block[:196])==struct.unpack('<I',block[196:])[0],'STREAM_CRC')
        values=struct.unpack('<ddB3x5d5d12dI',block);left,right,order=values[:3]
        need(type(order) is int and 1<=order<=5 and left==last and left<right<=86400.,'STREAM_ADJACENCY')
        shifts=values[3:8];denom=values[8:13];matrix=values[13:25]
        need(block[17:20]==b'\0'*3 and all(byte==0 for byte in block[20+8*order:60])
            and all(byte==0 for byte in block[60+8*order:100])
            and all(byte==0 for byte in block[100+16*(order+1):196]),'STREAM_POSITIVE_ZERO_PADDING')
        steps.append(Step(t_old=left,t=right,D=[list(matrix[2*i:2*i+2]) for i in range(order+1)],
            t_shift=shifts[:order],denom=denom[:order],coordinate_scales=header['coordinate_scales'],
            coordinates=header['coordinates'],amount_basis=header['amount_basis'],
            concentration_unit=header['concentration_unit'],clock_unit=header['clock_unit'],
            provenance=header['provenance']))
        last=right
    need(last==86400.,'STREAM_COMPLETE_COVERAGE')
    return steps


def strict_json(payload):
    def pairs(rows):
        answer={}
        for key,value in rows:
            need(key not in answer,'DUPLICATE_JSON_KEY');answer[key]=value
        return answer
    return json.loads(payload,object_pairs_hook=pairs,
        parse_constant=lambda value:(_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def select_quadrature(np,payload):
    """Only four named nine-value source arrays are decompressed/decoded."""
    need(type(payload) is bytes and len(payload)<=3670016,'PARENT_CHECKPOINT_BYTES')
    selected={};buffers={}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        rows=archive.infolist();names=[row.filename for row in rows]
        need(len(names)==len(set(names)) and len(names)<=64 and not archive.comment,'PARENT_NPZ_DIRECTORY')
        for case in SOURCE_CASES:
            name=case+'_quadrature_amounts.npy'
            need(names.count(name)==1,'SELECTED_QUADRATURE_MEMBER')
            info=archive.getinfo(name)
            need(info.file_size<=1024 and not info.flag_bits&1,'QUADRATURE_MEMBER_CAP')
            with archive.open(info) as stream:body=stream.read(1025)
            need(len(body)==info.file_size and len(body)>=10 and body[:8]==b'\x93NUMPY\x01\x00','QUADRATURE_NPY_VERSION')
            size=struct.unpack('<H',body[8:10])[0];end=10+size
            need(end%16==0 and end<=len(body) and body[end-1:end]==b'\n','QUADRATURE_NPY_HEADER')
            header=ast.literal_eval(body[10:end].decode('ascii'))
            need(type(header) is dict and set(header)=={'descr','fortran_order','shape'}
                and header['descr']=='<f8' and header['fortran_order'] is False
                and type(header['shape']) is tuple and len(header['shape'])==1
                and type(header['shape'][0]) is int and header['shape']==(9,)
                and len(body)==end+72,'QUADRATURE_EXACT_NPY_LAYOUT')
            buffers[case]=body[end:]
    # All four selected metadata barriers are checked before any numeric decode.
    for case,body in buffers.items():
        values=np.frombuffer(body,dtype='<f8').copy()
        need(np.isfinite(values).all() and (values>=0).all(),'QUADRATURE_NONNEGATIVE_DOMAIN')
        selected[case]=values
    return selected


def recipe_document(recipe):
    need(recipe['reference']['event']=='DUSP6_protein' and recipe['reference']['length']==381
        and recipe['tRNA_cancellation_verified'] is True and len(recipe['chargers'])==20,'FULL381_NATIVE_RECIPE')
    currencies=recipe['currencies'];net=dict(recipe['net_terms']);mapped={}
    need(len(net)==len(recipe['net_terms']),'UNIQUE_NET_RECIPE_TERMS')
    for role,coefficient in ROLE_VECTOR.items():
        identifier=currencies[role][0]
        need(net.get(identifier)==coefficient,'EXACT_CONTINUOUS_CURRENCY_RECIPE')
        mapped[identifier]={'state':ROLE_STATES[role],'coefficient':coefficient,
            'quantity_basis':'reference_M_to_mol_per_cell_hypothesis','compartment':'c'}
    free=recipe['free_amino_ids'];counts=recipe['counts']
    boundary={identifier:net[identifier] for identifier in free if identifier in net}
    need(sum(-value for value in boundary.values())==381 and len(counts)==20,'ALL_AMINO_ACID_RESOURCE_TERMS')
    boundary.update({currencies['water'][0]:-761,currencies['proton'][0]:1141,
        'VHC_DUSP6_signal_replay_chain_c':1})
    need(all(net.get(name)==value for name,value in boundary.items())
        and set(net)==set(mapped)|set(boundary),'COMPLETE_RECIPE_OWNERSHIP_NO_EXTRAS')
    return {'schema':'dusp6_continuous_recipe_v1','literal_recipe':recipe,'mapped_currency_terms':mapped,
        'boundary_terms':sorted(boundary.items()),'boundary_owner':'external_declared_reservoir_or_sink',
        'boundary_supply_or_acceptance_proven':False,'gross_tRNA_availability_proven':False,
        'target_volume_L_per_cell_hypothesis':TARGET_VOLUME,'applied_as_one_common_rate_vector':True}


HYPOTHESES={'source_amount_coordinate_as_mol_per_reference_cell':True,
    'operational_source_seconds_to_minutes_factor':60,'physical_source_clock_validated':False,
    'constant_target_5p25pL_aqueous_volume':True,'free_chemical_coordinate_mapping':True,
    'generic_NTP_NDP_as_GTP_GDP':True,'initial_zero_inert_PPi':True,
    'unchanged_background_ATPase_partition':True,'additional_demand_may_double_count_unknown_basal_ownership':True,
    'AA_water_proton_product_supply_or_acceptance_proven':False,'gross_tRNA_availability_proven':False,
    'feedback_to_expression':False,'biological_completion_law_or_physiological_prediction':False}
CONTRAST='ADDITIONAL continuous one-way native DUSP6 synthesis-equivalent demand over unchanged ATPase'
REFERENCE_DEFINITION={'path':REFERENCE,'index':3,'kind':'protein','event':'DUSP6_protein',
    'reference':'NP_001937.2','length':381,
    'sequence_sha256':'a3c4d3b475ea0a5398eb20373665b8dca4241551e22af0208ad07803377fc514'}
SOURCE_REQUEST_DEFINITION={'admission':SOURCE_ADMISSION,'admission_must_accept_retained_dataset':True,
    'required_additional_source_proofs':['constructor_reference_verified',
        'coordinate_scale_reference_verified','bindings_copy_scope_verified'],
    'original_source_passed_must_remain_false':True,'cases':list(SOURCE_CASES),
    'source_streams':list(SOURCE_STREAMS),'metadata':SOURCE_METADATA,'checkpoints':SOURCE_CHECKPOINTS,
    'only_checkpoint_values_opened':[case+'_quadrature_amounts.npy' for case in SOURCE_CASES],
    'quadrature_scalars':36,'states_rates_counters_decoded':False,
    'curve_coordinates':['m_DUSP6','EIF4E'],'curve_clock':'source_second','q_unit':'mol_per_source_second',
    'interpolate_sparse_counters':False,'new_native_source_or_LP_solves':0}


def assignments(name):
    tree=ast.parse((ROOT/name).read_text())
    return {node.targets[0].id:node.value for node in tree.body if isinstance(node,ast.Assign)
        and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)}


def static_core_names():
    rows=assignments(CORE);states=rows['_NOMINAL_INITIAL_STATE']
    need(isinstance(states,ast.Dict) and all(isinstance(key,ast.Constant) and type(key.value) is str
        for key in states.keys),'STATIC_STATE_KEYS_ONLY')
    names=tuple(key.value for key in states.keys);rates=ast.literal_eval(rows['RATE_NAMES'])
    need(len(set(names))==27 and len(rates)==17,'STATIC27_17');return names,rates


def shared_metadata():
    metadata,overlay=read(ENVIRONMENT),read(OVERLAY)
    need(overlay['base_receipt_sha256']==FIXED_PINS[ENVIRONMENT],'LIBRARY_PUBLIC_PARENT')
    packages={name:metadata['packages'][name] for name in ('numpy','scipy')}
    need([row['version'] for row in packages.values()]==['2.4.6','1.17.1']
        and all(row['mode']=='existing_read_only' for row in packages.values()),'PINNED_TWO_LIBRARIES')
    return packages


def contracts():
    names,rates=static_core_names()
    return {'schema':PHASE+'_metadata_contract','protocol':PROTOCOL,'criteria':CRITERIA,'limits':LIMITS,
        'hypotheses':HYPOTHESES,'contrast':CONTRAST,'state_order':[*names,'PPi_accounting','cumulative_q_mol'],
        'state_units':['M']*28+['mol_per_reference_cell_hypothesis'],'rate_order':list(rates),
        'reference':REFERENCE_DEFINITION,'source_request_definition':SOURCE_REQUEST_DEFINITION,
        'role_states':ROLE_STATES,'whole_vector':ROLE_VECTOR,'formal_P_weights':FORMAL_P,
        'target_volume_L_per_cell_hypothesis':TARGET_VOLUME,'raw_bounds':RAW_BOUNDS,'raw_names':list(raw_names()),
        'raw_complete_forecast':raw_forecast(),
        'phase_files':list(PHASE_FILES),'read_only_reuse':shared_metadata(),
        'reused_functions':{'kinetic_helper':['ArrayJournal','verify_libraries'],
            'recipe_helper':['compile_recipe'],'forcing':['DenseStep','PiecewiseProjection','native_birth_rate']},
        'old_main_or_resources_called':False,'held_globals_mutated':False,'new_HTTP_calls':0,'new_private_bytes':0,
        'source_values_or_kinetic_defaults_read_during_metadata':False}


def raw_forecast():
    # Fixed numeric shapes plus maximum complete document widths. A 256B NPY
    # header and 256B ZIP envelope per member exceed this closed namespace's
    # actual headers, so this bound also covers uncompressible float payloads.
    data=29*8+140*(8+29*8+17*8+8)+65536+16384
    return {'numeric_and_max_document_bytes':data,'maximum_expanded_NPY_bytes':data+51*256,
        'maximum_STORED_equivalent_ZIP_bytes':data+51*512,'member_count':51,
        'compression_ratio_assumption':False}


def profile_contract():
    return {'schema':PHASE+'_plan','phase':PHASE,'maximum_code_bytes':1048576,
        'maximum_author_bytes':98304,'independent_saved_review_maximum_bytes':131072,
        'maximum_root_bytes':28672,'maximum_profiles_bytes':32768,'maximum_result_bytes':65536,
        'maximum_artifact_bytes':262144,'maximum_findings_bytes':12288,'maximum_closure_bytes':8192,
        'maximum_log_exit_bytes':8192,'maximum_manufactured_staging_bytes':32768,
        'metadata_contract_sha256':hashlib.sha256(encoded(contracts())).hexdigest(),
        'protocol':PROTOCOL,'criteria':CRITERIA,'hypotheses':HYPOTHESES,'contrast':CONTRAST,
        'source_request_definition':SOURCE_REQUEST_DEFINITION,'limits':LIMITS,'phase_files':list(PHASE_FILES)}


def require_plan(plan,frozen=True):
    need(plan.get('status')==('FROZEN' if frozen else 'DRAFT') and set(plan.get('input_sha256',{}))==set(INPUTS),
        'EXACT_PLAN_INPUTS')
    need(all(encoded(plan.get(key))==encoded(value) for key,value in profile_contract().items()),'PROFILE_CONTRACT')
    need(all(plan['input_sha256'].get(name)==checksum for name,checksum in FIXED_PINS.items()),'FIXED_PINS')
    need(set(plan.get('approval_sha256',{}))==({ROOT_REVIEW,PEER_REVIEW} if frozen else set()),'APPROVAL_SET')


def verify_approvals(plan,plan_sha,peer_sha):
    need(digest(ROOT/FINAL)==plan_sha and plan['approval_sha256'][PEER_REVIEW]==peer_sha,'FINAL_PROTOCOL_PEER')
    for name,checksum in plan['approval_sha256'].items():public_identity(name,checksum)
    draft,peer,root=read(DRAFT),read(PEER_REVIEW),read(ROOT_REVIEW)
    need(peer['passed'] is root['passed'] is True and peer['draft_sha256']==root['draft_sha256']==digest(ROOT/DRAFT)
        and peer['metadata_contract_sha256']==root['metadata_contract_sha256']==plan['metadata_contract_sha256']
        and root['peer_sha256']==peer_sha and root['producer_sha256']==plan['input_sha256'][ROOT_PRODUCER],
        'ACYCLIC_APPROVALS')
    need(encoded(plan)==encoded(dict(draft,status='FROZEN',approval_sha256=plan['approval_sha256'])),
        'ONLY_STATUS_APPROVAL_FREEZE')


def held_functions(name,functions):
    public_identity(name,FIXED_PINS[name])
    namespace=runpy.run_path(str(ROOT/name),run_name='explicit_immutable_continuous_helpers')
    return SimpleNamespace(**{key:namespace[key] for key in functions})


def authenticate(plan,libraries=False):
    for name,checksum in plan['input_sha256'].items():public_identity(name,checksum)
    if libraries:held_functions(HELPER,('verify_libraries',)).verify_libraries(shared_metadata())


def phase_inventory():
    rows={};identities=set()
    for name in PHASE_FILES:
        path=ROOT/name
        if not path.exists():need(not path.is_symlink(),'PHASE_DANGLING_LINK');continue
        item=path.lstat();identity=(item.st_dev,item.st_ino)
        need(stat.S_ISREG(item.st_mode) and not path.is_symlink() and path.resolve()==path
            and item.st_nlink==1 and identity not in identities,'OWNED_REGULAR_SINGLE_LINK')
        rows[name]=item.st_size;identities.add(identity)
    return rows


def resource_probe():
    usage=resource.getrusage(resource.RUSAGE_SELF)
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    return {'free':shutil.disk_usage(ROOT).free,'memory':memory,
        'rss':usage.ru_maxrss*1024,'cpu':usage.ru_utime+usage.ru_stime}


def resources(plan,extra=0,pre=True,baseline=None,scan=True):
    need(type(extra) is int and extra>=0,'PENDING_BYTES')
    policy=read(POLICY);present=phase_inventory();actual=sum(present.values())
    groups=((AUTHOR_FILES,98304),((SAVED_PRODUCER,SAVED_TEST,SAVED_REVIEW),131072),
        ((ROOT_PRODUCER,),28672),((DRAFT,FINAL,ROOT_REVIEW,PEER_REVIEW),32768),
        ((RESULT,),65536),((RAW,),262144),((FINDINGS,),12288),((CLOSURE,),8192),((LOG,EXIT),8192))
    need(all(sum(present.get(name,0) for name in names)<=cap for names,cap in groups),'COMPONENT_CAP')
    need(policy[PHASE+'_scope']['maximum_complete_bytes']==1048576,'SEALED_PHASE_SCOPE')
    if scan:
        nonphase=sum(path.stat().st_size for path in ROOT.rglob('*')
            if path.relative_to(ROOT).as_posix() not in PHASE_FILES and path.is_file())
        if baseline is not None:baseline['nonphase']=max(nonphase,baseline.get('nonphase',0));nonphase=baseline['nonphase']
    else:
        need(type(baseline) is dict and type(baseline.get('nonphase')) is int,'EXPLICIT_NONPHASE_BASELINE')
        nonphase=baseline['nonphase']
    future=sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future+=policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    current=policy['open_phases'][PHASE]['remaining_bytes'];need(current==1048576,'CURRENT_PHASE_RESERVE')
    upper=project_bound(nonphase,actual,future-current,extra);probe=resource_probe()
    need(upper<=policy['maximum_project_path_visible_bytes']
        and probe['free']-future-extra>=policy['minimum_filesystem_free_bytes']
        and probe['memory']>=LIMITS['prelaunch_MemAvailable_bytes' if pre else 'live_MemAvailable_bytes']
        and probe['cpu']<=240 and probe['rss']<=536870912,'RESOURCE_ENVELOPE')
    return {'phase_bytes':actual,'nonphase_project_bytes':nonphase,'project_upper_bound':upper,
        'project_composed_snapshot_bytes':nonphase+actual,'project_snapshot_is_atomic':False,
        'full_nonphase_scan':scan,'reserved_remaining_bytes':future,'filesystem_free_bytes':probe['free'],
        'MemAvailable_bytes':probe['memory']}


def load_core():
    public_identity(CORE,FIXED_PINS[CORE])
    specification=importlib.util.spec_from_file_location('held_continuous_minute_core',ROOT/CORE)
    module=importlib.util.module_from_spec(specification);specification.loader.exec_module(module)
    return module


def numerical_modules(packages):
    np=importlib.import_module('numpy');scipy=importlib.import_module('scipy')
    solve=importlib.import_module('scipy.integrate').solve_ivp
    origins=module_origins(packages,np,scipy)
    return np,scipy,solve,origins


def module_origins(packages,np,scipy):
    origins={}
    for name,module in (('numpy',np),('scipy',scipy)):
        origin=Path(module.__file__).resolve();site=Path(packages[name]['site_root']).resolve()
        need(module.__version__==packages[name]['version'] and origin.is_relative_to(site/name),'LOADED_LIBRARY_ORIGIN')
        checksum=digest(origin);relative=origin.relative_to(site).as_posix()
        rows=[row for row in csv.reader((Path(packages[name]['dist_info'])/'RECORD').read_text().splitlines())
            if row[0]==relative]
        need(len(rows)==1 and len(rows[0])==3 and rows[0][1]=='sha256='+base64.urlsafe_b64encode(
            bytes.fromhex(checksum)).rstrip(b'=').decode() and rows[0][2]==str(origin.stat().st_size),
            'LOADED_ORIGIN_CURRENT_RECORD_MEMBERSHIP')
        origins[name]={'version':module.__version__,'file':str(origin),'sha256':checksum}
    return origins


def library_snapshot(packages):
    held_functions(HELPER,('verify_libraries',)).verify_libraries(packages)
    return {name:{'METADATA':digest(Path(row['dist_info'])/'METADATA'),
        'RECORD':digest(Path(row['dist_info'])/'RECORD'),'site_root':row['site_root']}
        for name,row in packages.items()}


def compile_recipe_source():
    """Actual reference count compilation; never called by metadata functions."""
    reference=read(REFERENCE)['references'][REFERENCE_DEFINITION['index']]
    need(all(reference[key]==REFERENCE_DEFINITION[key] for key in
        ('kind','event','reference','length','sequence_sha256')),'CANONICAL_DUSP6381_REFERENCE')
    rows=assignments(BIO);amino=ast.literal_eval(rows['AA_BINDINGS']);currencies=ast.literal_eval(rows['CURRENCIES'])
    function=held_functions(RECIPE_HELPER,('compile_recipe',)).compile_recipe
    recipe=function(reference,amino,currencies,read(CHARGERS),context='Human2_Ham')
    volume=read(VOLUME_SOURCE)
    need(volume['passed'] is True and type(volume['source']['cytoplasm_litre']) is float
        and volume['source']['cytoplasm_litre'].hex()==TARGET_VOLUME.hex(),'DECLARED_TARGET_VOLUME')
    return recipe_document(recipe)


class CheckedJournal:
    """The held append/fsync journal, with bounded numeric shape/write guards."""
    def __init__(self,np,path,journal_class,guard):
        self.np=np;self.guard=guard;self.keys=set();self.expanded=0
        self.inner=journal_class(np,path,maximum_bytes=262144)

    def append(self,arrays):
        need(not self.keys&set(arrays) and set(arrays)<=set(raw_names()),'FRESH_OWNED_RAW_NAMES')
        pending=0;expanded=0
        for name,value in arrays.items():
            array=self.np.asarray(value)
            need(array.dtype in (self.np.dtype('float64'),self.np.dtype('uint8')),'OWNED_RAW_NUMERIC_DTYPE')
            buffer=io.BytesIO();self.np.save(buffer,array,allow_pickle=False);size=buffer.tell()
            need(size<=131072,'PER_NPY_CAP');expanded+=size
            if name=='shared_recipe':need(array.ndim==1 and array.dtype==self.np.dtype('uint8') and array.size<=65536,'RECIPE_BYTES')
            elif name=='source_request':need(array.ndim==1 and array.dtype==self.np.dtype('uint8') and array.size<=16384,'SOURCE_REQUEST_BYTES')
            pending+=size+size//1000+256+2*len(name)
        need(self.expanded+expanded<=196608,'EXPANDED_NPZ_CAP')
        self.guard(pending+4096)
        self.inner.append(arrays);self.keys.update(arrays);self.expanded+=expanded


def source_snapshot(identities):
    need(type(identities) is dict and set(identities)==set(SOURCE_ARTIFACTS),'EXACT_SOURCE_ARTIFACT_SET')
    result={}
    directory=ROOT/SOURCE_RUN;directory_stat=directory.lstat()
    need(directory.resolve()==directory and not directory.is_symlink()
        and stat.S_ISDIR(directory_stat.st_mode) and stat.S_IMODE(directory_stat.st_mode)==0o700
        and directory_stat.st_uid==os.getuid()==1000
        and {path.name for path in directory.iterdir()}=={Path(name).name for name in SOURCE_ARTIFACTS},
        'SOURCE_DIRECTORY_IDENTITY')
    for name,expected in identities.items():
        path=ROOT/name;item=path.lstat()
        need(path.resolve()==path and stat.S_ISREG(item.st_mode) and not path.is_symlink()
            and item.st_nlink==1 and item.st_uid==1000 and stat.S_IMODE(item.st_mode)==expected['mode']==0o600
            and item.st_size==expected['bytes'],'SOURCE_REGULAR_IDENTITY')
        observed={'bytes':item.st_size,'sha256':digest(path),'mode':stat.S_IMODE(item.st_mode)}
        after=path.lstat()
        need((item.st_dev,item.st_ino,item.st_size,item.st_mtime_ns,item.st_mode)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_mode),'SOURCE_CHANGED_DURING_HASH')
        need(encoded(observed)==encoded(expected),'ADMITTED_SOURCE_ARTIFACT_IDENTITY')
        result[name]=observed
    return result


def make_source(np,forcing,identities,source_protocol_sha,source_metadata_sha):
    """Actual projected bases + metadata + 36 declared source integral scalars."""
    before=source_snapshot(identities);metadata=strict_json((ROOT/SOURCE_METADATA).read_bytes())
    need(metadata['schema']=='native_dusp6_dense_source_metadata_v1'
        and metadata['protocol_sha256']==source_protocol_sha
        and metadata['metadata_contract_sha256']==source_metadata_sha
        and metadata['times_source_seconds']==list(SOURCE_SECONDS),'ADMITTED_SOURCE_METADATA_CONTEXT')
    amounts=select_quadrature(np,(ROOT/SOURCE_CHECKPOINTS).read_bytes());curves={};headers={};step_count=0
    for case,path in zip(SOURCE_CASES,SOURCE_STREAMS):
        entry=metadata['cases'][case];constants=entry['qconstants']
        need(set(constants)=={'kappa','Km','source_volume','concentration_unit','clock_unit','provenance'}
            and constants['concentration_unit']=='nM' and constants['clock_unit']=='source_second'
            and constants['provenance']=='native_dusp6_dense_source_v1/'+case,'NATIVE_Q_UNIT_CONTEXT')
        header={'schema':'native_dusp6_dense_stream_v1','case':case,'protocol_sha256':source_protocol_sha,
            'metadata_contract_sha256':source_metadata_sha,'coordinates':['m_DUSP6','EIF4E'],
            'coordinate_scales':entry['projected_coordinate_scales'],'amount_basis':'retained_native_amount_coordinates',
            'concentration_unit':'nM','clock_unit':'source_second','provenance':'native_dusp6_dense_source_v1/'+case,
            'record_format':'<ddB3x5d5d12dI','record_bytes':200,'t_start':0.,'t_stop':86400.}
        steps=decode_stream((ROOT/path).read_bytes(),header,forcing.DenseStep);step_count+=len(steps)
        piece=forcing.PiecewiseProjection(steps,knot_owner='right')
        # Bind the loop's case and constants; no mutable module/global clock.
        def curve(time,projection=piece,parameters=constants,provenance=header['provenance']):
            values=projection.evaluate_concentrations(float(time))
            return forcing.native_birth_rate(float(values[0]),float(values[1]),
                kappa=parameters['kappa'],Km=parameters['Km'],source_volume=parameters['source_volume'],
                concentration_unit='nM',clock_unit='source_second',provenance=provenance)
        curves[case]=curve;headers[case]=header
    need(step_count<=10000 and source_snapshot(identities)==before,'SOURCE_COMPLETE_AND_UNCHANGED')
    return SimpleNamespace(curves=curves,amounts=amounts,headers=headers,identities=before,
        qconstants={case:metadata['cases'][case]['qconstants'] for case in SOURCE_CASES},
        accepted_dense_steps=step_count)


def write_exclusive(name,payload,cap,guard):
    need(len(payload)<=cap,'PUBLICATION_CAP');guard(len(payload));path=ROOT/name
    descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream:
        need(stream.write(payload)==len(payload),'COMPLETE_PUBLIC_WRITE');stream.flush();os.fsync(stream.fileno())


def source_graph(plan):
    """Four selected PUBLIC documents authorize later source-byte access.

    The V1d result admits a retained dataset while its original producer remains
    false. No parent output path is discovered recursively or traversed here.
    """
    pins=plan['input_sha256'];admission=read(SOURCE_ADMISSION);source=read(SOURCE_RESULT)
    monitor=read(SOURCE_ADMISSION_MONITOR);closure=read(SOURCE_ADMISSION_CLOSURE)
    need(admission['schema']=='native_dusp6_dense_source_saved_review_v1d'
        and admission['protocol_sha256']==pins[SOURCE_ADMISSION_PLAN]
        and all(admission.get(key) is True for key in ('passed','saved_dataset_accepted','qualified_failure',
            'preservation_passed','replay_complete','numerical_criteria_passed','all_eight_operation_trees_verified',
            'metadata_copy_scope_verified','prior_V1b_failure_preserved','raw_mode_owner_links_verified_before_after',
            'constructor_reference_verified','coordinate_scale_reference_verified','bindings_copy_scope_verified'))
        and admission['original_source_stage_passed'] is False and admission['source_protocol_success_claimed'] is False
        and admission['failure'] is None,'PASSED_V1D_DATASET_ADMISSION')
    need(source['passed'] is False and source['protocol_sha256']==pins[SOURCE_FINAL], 'ORIGINAL_FALSE_SOURCE_PRESERVED')
    need(monitor['schema']=='native_dusp6_dense_source_saved_exit_v1d' and monitor['passed'] is True
        and monitor['protocol_sha256']==pins[SOURCE_ADMISSION_PLAN] and monitor['review_sha256']==pins[SOURCE_ADMISSION]
        and type(monitor['controller_returncode']) is int and monitor['controller_returncode']==0
        and monitor['stop_reason'] is None and monitor['owned_descendants_remaining_at_exit']==[],
        'PASSED_V1D_EXTERNAL_MONITOR')
    need(closure['schema']=='native_dense_saved_preservation_v1d' and closure['preservation_passed'] is True
        and closure['saved_dataset_accepted'] is True and closure['protocol_sha256']==pins[SOURCE_ADMISSION_PLAN]
        and closure['review_sha256']==pins[SOURCE_ADMISSION] and closure['monitor_sha256']==pins[SOURCE_ADMISSION_MONITOR],
        'PASSED_V1D_PRESERVATION')
    identities=admission['raw_artifacts']
    need(type(identities) is dict and set(identities)==set(SOURCE_ARTIFACTS)
        and encoded(closure['source_raw_artifacts'])==encoded(identities),'SIX_ADMITTED_SOURCE_ARTIFACTS')
    need(set(source['raw_artifacts'])==set(SOURCE_ARTIFACTS),'COMPLETE_ORIGINAL_SOURCE_ARTIFACTS')
    for name,row in identities.items():
        need(type(row) is dict and set(row)=={'bytes','sha256','mode'} and type(row['bytes']) is int
            and row['bytes']>0 and type(row['mode']) is int and row['mode']==384
            and type(row['sha256']) is str and len(row['sha256'])==64
            and encoded(source['raw_artifacts'][name])==encoded({key:row[key] for key in ('bytes','sha256')}),
            'ORIGINAL_ADMITTED_RAW_LINK')
    need(sum(row['bytes'] for row in identities.values())<=3670016,'ADMITTED_PARENT_RAW_CAP')
    return {'identities':identities,'source_protocol_sha256':pins[SOURCE_FINAL],
        'source_metadata_contract_sha256':source['metadata_contract_sha256'],
        'admission_sha256':pins[SOURCE_ADMISSION],'original_source_stage_passed':False,
        'original_source_sha256':pins[SOURCE_RESULT]}


def finish_checks(report,checks):
    """Attempt every acquired postcheck; success never promotes an earlier false."""
    flags={};failures={}
    for label,function in checks.items():
        try:function();flags[label]=True
        except Exception as error:
            flags[label]=False;failures[label]=failure_record(error);report['passed']=False
            if report.get('failure') is None:report['failure']=failures[label]
    report['preservation_checks']=flags
    if failures:report['final_check_failure']=failures
    return flags


def owned_raw_record(authorized,journal):
    # A constructor may expose bytes and then raise before returning its object.
    # Authorization is acquired by creating the fresh canonical run directory,
    # not by successfully assigning a journal instance.
    need(authorized is True,'RAW_NAMESPACE_UNAVAILABLE')
    path=ROOT/RAW
    if not path.exists():
        need(not path.is_symlink() and journal is None,'OWN_RAW_DISAPPEARED')
        return {'path':RAW,'present':False,'member_accounting_available':False}
    item=path.lstat()
    need(path.resolve()==path and not path.is_symlink() and stat.S_ISREG(item.st_mode)
        and item.st_uid==os.getuid() and item.st_nlink==1 and stat.S_IMODE(item.st_mode)==0o600
        and item.st_size<=262144,'OWN_RAW_REGULAR_IDENTITY')
    checksum=digest(path);after=path.lstat()
    need((item.st_dev,item.st_ino,item.st_size,item.st_mtime_ns,item.st_mode)==
        (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_mode),'OWN_RAW_CHANGED_DURING_HASH')
    return {'path':RAW,'present':True,'bytes':item.st_size,'sha256':checksum,'mode':stat.S_IMODE(item.st_mode),
        'member_accounting_available':journal is not None,
        'completed_append_members':sorted(journal.keys) if journal is not None else None,
        'expanded_NPY_bytes':journal.expanded if journal is not None else None}


def main(plan_sha,peer_sha):
    started=time.monotonic();prior_handler=signal.getsignal(signal.SIGALRM)
    def expired(*_):raise TimeoutError('CONTINUOUS_WORK_OR_WHOLE_WALL')
    plan=read(FINAL);require_plan(plan,frozen=True);verify_approvals(plan,plan_sha,peer_sha)
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,300-(time.monotonic()-started)))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(240,240))
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':plan_sha,
        'peer_sha256':peer_sha,'metadata_contract_sha256':plan['metadata_contract_sha256'],
        'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],'segments':[],
        'new_native_source_or_LP_solves':0,'physical_source_clock_validated':False,
        'biological_completion_or_experimental_prediction_claimed':False}
    public_acquired=False;source_before=library_before=packages=runtime=origins=None;baseline={};journal=None
    prior_umask=None;raw_authorized=False
    try:
        authenticate(plan);public_acquired=True
        admitted=source_graph(plan)  # Must pass before parent RAW or libraries.
        report['resources_before']=resources(plan,pre=True,baseline=baseline)
        packages=shared_metadata();library_before=library_snapshot(packages)
        np,scipy,solve,origins=numerical_modules(packages);runtime=(np,scipy)
        forcing=held_functions(FORCING,('DenseStep','PiecewiseProjection','native_birth_rate'))
        source_before=source_snapshot(admitted['identities'])
        source=make_source(np,forcing,admitted['identities'],admitted['source_protocol_sha256'],
            admitted['source_metadata_contract_sha256']);source_before=source.identities
        report['source_identity']=admitted;report['library_snapshot_before']=library_before
        report['loaded_origins']=origins
        recipe=compile_recipe_source();recipe_bytes=encoded(recipe)
        need(len(recipe_bytes)<=65536,'COMPLETE_RECIPE_PUBLICATION_CAP')
        source_request={'schema':'continuous_DUSP6_source_request_v1','admission':admitted,
            'headers':source.headers,'qconstants':source.qconstants,
            'quadrature_amounts_mol':{case:source.amounts[case].tolist() for case in SOURCE_CASES},
            'sparse_interpolation':False,'source_meter_requested_units':'mol_per_reference_cell_hypothesis'}
        request_bytes=encoded(source_request);need(len(request_bytes)<=16384,'SOURCE_REQUEST_CAP')
        path=ROOT/RAW;need(not path.exists() and not path.parent.exists()
            and path.parent.resolve()==path.parent,'FRESH_RUN_NAMESPACE')
        prior_umask=os.umask(0o077)
        path.parent.mkdir(mode=0o700)
        raw_authorized=True
        def raw_guard(extra):
            used=path.stat().st_size if path.exists() else 0
            need(used+extra<=262144,'RAW_NEXT_WRITE_CAP')
            resources(plan,extra=extra,pre=False,baseline=baseline,scan=False)
        journal_class=held_functions(HELPER,('ArrayJournal',)).ArrayJournal
        journal=CheckedJournal(np,path,journal_class,raw_guard)
        journal.append({'shared_recipe':np.frombuffer(recipe_bytes,dtype=np.uint8),
            'source_request':np.frombuffer(request_bytes,dtype=np.uint8)})
        core=load_core()
        traces,initial,parameters=execute(np,solve,core,journal,report,source,volume=TARGET_VOLUME)
        report['nominal_parameters']=parameters
        report['assessment']=assess(np,core,traces,initial,source)
        need(len(journal.keys)==51 and sum(trace.y.shape[1] for trace in traces.values())==140,
            'COMPLETE_12_SOLVE_140_RECORD_NAMESPACE')
        need(report['assessment']['passed'] is True,'REGISTERED_NUMERICAL_CRITERIA')
        report['passed']=True
    except Exception as error:
        report['passed']=False;report['failure']=failure_record(error)
    try:
        signal.setitimer(signal.ITIMER_REAL,max(.001,330-(time.monotonic()-started)))
        def public_after():
            need(public_acquired,'PUBLIC_BASELINE_UNAVAILABLE')
            authenticate(plan);verify_approvals(plan,plan_sha,peer_sha)
        def source_after():
            need(source_before is not None,'SOURCE_BASELINE_UNAVAILABLE')
            need(source_snapshot(source_before)==source_before,'SOURCE_CHANGED_AFTER')
        def library_after():
            need(library_before is not None,'LIBRARY_BASELINE_UNAVAILABLE')
            need(library_snapshot(packages)==library_before,'LIBRARIES_CHANGED_AFTER')
            if runtime is not None:need(module_origins(packages,*runtime)==origins,'LOADED_ORIGINS_CHANGED_AFTER')
        def resources_after():
            need(public_acquired,'PUBLIC_BASELINE_UNAVAILABLE')
            report['resources_after']=resources(plan,pre=False,baseline=baseline)
        def raw_after():
            report['raw']=owned_raw_record(raw_authorized,journal)
        def wall_after():
            report['elapsed_seconds']=float(time.monotonic()-started)
            need(report['elapsed_seconds']<330,'WHOLE_CONTINUOUS_WALL')
        flags=finish_checks(report,{'public':public_after,'source':source_after,'libraries':library_after,
            'raw':raw_after,'resources':resources_after,'whole_wall':wall_after})
        report.update(all_inputs_unchanged_after=flags['public'],source_unchanged_after=flags['source'],
            libraries_unchanged_after=flags['libraries'])
        payload=bounded_result(report)
        write_exclusive(RESULT,payload,65536,lambda extra:resources(plan,extra=extra,pre=False,baseline=baseline))
        return strict_json(payload)['passed']
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.);signal.signal(signal.SIGALRM,prior_handler)
        if prior_umask is not None:os.umask(prior_umask)


if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('PLAN_SHA PEER_SHA required')
    raise SystemExit(0 if main(sys.argv[1],sys.argv[2]) else 1)
