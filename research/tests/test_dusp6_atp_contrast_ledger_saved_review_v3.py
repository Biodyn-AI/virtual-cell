"""Manufactured engine-free grid evidence and its explicit integral limitation."""
import copy
import importlib.util
import io
from pathlib import Path
import struct
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def review():
    spec=importlib.util.spec_from_file_location('contrast_grid',ROOT/'code_history/review_dusp6_atp_contrast_ledger_saved_v3.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def packet(review):
    names=('ATP','ADP','AMP','NTP','NDP','Phosphate','NAD','NADH','Phosphocreatine','Creatine',
        *(f'other{i}' for i in range(12)),*review.CONSTANT_CORE_COORDINATES)
    model={'state_names':names,'rate_names':(*review.ATP_REACTIONS,*(f'r{i}' for i in range(9))),
        'initial':{name:1. for name in names}}
    model['stoichiometry']=(tuple(review.ATP_COEFFICIENTS)+(0,)*9,)+((0,)*17,)*26
    initial=np.array([1.]*27+[0.,0.],dtype='<f8');arrays={'initial':initial};segments=[]
    amounts={case:np.diff(review.SOURCE_SECONDS)*(i+1)*1e-16 for i,case in enumerate(review.SOURCE_CASES)}
    for accuracy in ('coarse','fine'):
        for case in ('baseline','zero',*review.SOURCE_CASES):
            label=accuracy+'_'+case
            times=np.r_[0.,np.geomspace(1e-5,100.,19)] if case=='baseline' else np.array(review.SOURCE_SECONDS)/60.
            q=0. if case in ('baseline','zero') else (review.SOURCE_CASES.index(case)+1)*1e-16
            meter=q*times*60.;loaded=np.tile(initial[:,None],(1,len(times)))
            for role,coefficient in review.VECTOR.items():
                index=27 if role=='PPi' else names.index(review.ROLE_STATES[role])
                loaded[index]+=coefficient*meter/2.
            loaded[28]=meter
            states=loaded if case in ('baseline','zero') else np.vstack((loaded,
                np.tile(initial[:,None],(1,len(times))),np.zeros((8,len(times)))))
            arrays.update({label+'_times':times,label+'_states':states,label+'_rates':np.zeros((17,len(times))),
                label+'_q':np.full((1,len(times)),q)})
            segments.append({'label':label,'solver_returned':True,'solver':{'success':True,'message':'manufactured',
                'nfev':1,'njev':0,'nlu':0},'state_shape':list(states.shape),'rate_columns':len(times),'q_columns':len(times),'internal_state_shape':[56 if case in review.SOURCE_CASES else 24,len(times)],
                'state_representation':'full_exact_constant_expansion'})
    arrays['shared_recipe']=np.frombuffer(review.encoded({'manufactured':'recipe'}),dtype='u1')
    arrays['source_request']=np.frombuffer(review.encoded({'manufactured':'request'}),dtype='u1')
    parent={name:(value[:29].copy() if name=='initial' or name.endswith('_states') else value.copy()) for name,value in arrays.items()}
    curves={case:(lambda time,q=(i+1)*1e-16:q) for i,case in enumerate(review.SOURCE_CASES)}
    segments.sort(key=lambda row:review.EXECUTION_ORDER.index(row['label']))
    return model,arrays,segments,amounts,curves,parent


def archive(arrays,method=zipfile.ZIP_DEFLATED):
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',compression=method) as handle:
        for name,value in arrays.items():
            body=io.BytesIO();np.save(body,value,allow_pickle=False);handle.writestr(name+'.npy',body.getvalue())
    return output.getvalue()


def audit(review,packet,*,source_passed=True):
    model,arrays,segments,amounts,curves,parent=packet
    decoded=review.read_npz(archive(arrays),state_count=66,complete=source_passed)
    old=review.read_npz(archive(parent),state_count=29,complete=True)
    return review.audit_grid(decoded,segments,model,amounts,curves,old,volume=2.,
        replay_rates=lambda state:{name:0. for name in model['rate_names']},source_passed=source_passed)


def test_complete_66state_51member_12segment_140point_grid_audit(review):
    report=audit(review,packet(review))
    assert report['passed'] and report['replay_complete'] and report['numerical_criteria_passed']
    assert report['published_state_columns']==report['rate_columns_replayed']==report['q_columns_replayed']==140
    assert report['independent_scope']=='saved_grid_only'
    assert report['individual_continuous_integrals_certified'] is False
    assert report['offgrid_zero_interpolation_certified'] is False
    assert report['ATP_contrast_balance_max_absolute_M']<=1e-12
    for row in report['ATP_ledger_diagnostics'].values():
        assert row['fine_direct_debit_M'][0]==0 and all(value<0 for value in row['fine_direct_debit_M'][1:])
        assert len(row['coarse_balance_residual_M'])==len(row['fine_balance_residual_M'])==10
        assert len(row['absolute_direct_debit_discrepancy_M'])==len(row['direct_debit_empirically_resolved'])==10
        assert row['rule']=='abs(fine)>abs(fine-coarse) and same nonzero sign'
    assert set(report['ATP_contrasts_vs_own_zero'])==set(review.SOURCE_CASES)


def test_both_precision_controls_precede_all_loaded_segments(review):
    values=packet(review)
    assert audit(review,values)['passed']
    values[2].sort(key=lambda row:review.LABELS.index(row['label']))
    with pytest.raises(ValueError,match='ORDERED_SEGMENT_PREFIX'):audit(review,values)


@pytest.mark.parametrize('column,value',((0,1),(8,1)))
def test_every_ATP_stoichiometric_coefficient_is_bound_to_primary_model(review,column,value):
    values=packet(review);matrix=[list(row) for row in values[0]['stoichiometry']];matrix[0][column]=value
    values[0]['stoichiometry']=tuple(tuple(row) for row in matrix)
    with pytest.raises(ValueError,match='ATP_STOICHIOMETRY'):audit(review,values)


def test_native_source_precision_is_separate_from_metabolic_precision_and_amplitude(review):
    values=packet(review)
    for accuracy in ('coarse','fine'):
        states=values[1][accuracy+'_no_EGF_tight_states'];states[58,1:]=2e-4;states[59,1:]=-2e-4
    report=audit(review,values)
    assert report['passed']
    assert report['source_precision_is_separate'] is True
    assert report['source_precision']['fine']['no_EGF']['contributions_max_absolute_M'][:2]==[2e-4,2e-4]
    assert report['source_precision']['fine']['no_EGF']['first28_states_max_absolute_M']>=0


def test_native_ATP_contrast_diagnostic_preserves_two_ownzero_subtractions(review):
    values=packet(review)
    for accuracy in ('coarse','fine'):
        values[1][accuracy+'_no_EGF_states'][0,1:]=.1
        values[1][accuracy+'_no_EGF_tight_states'][0,1:]=.2
    report=audit(review,values)
    expected=abs((.1-1.)-(.2-1.))
    assert expected!=abs(.1-.2)
    assert struct.pack('<d',report['source_precision']['fine']['no_EGF']['ATP_contrast_max_absolute_M'])==struct.pack('<d',expected)


def test_signed_compensating_corruption_is_explicitly_undetectable_at_saved_grid(review):
    values=packet(review)
    for accuracy in ('coarse','fine'):
        for case in review.SOURCE_CASES:
            states=values[1][accuracy+'_'+case+'_states']
            states[58,1:]=1e-4;states[59,1:]=-1e-4
    report=audit(review,values)
    assert report['passed'] and report['numerical_criteria_passed']
    assert report['individual_continuous_integrals_certified'] is False
    # Identical grid rates and a cancelling ledger sum cannot certify either
    # continuous integral. This intentionally passes the stated point criteria.
    assert any(row['fine_contributions_M'][0][1]>0 for row in report['ATP_ledger_diagnostics'].values())


def test_unbalanced_or_nonfinite_ledger_and_nonzero_zero_control_are_rejected(review):
    values=packet(review)
    values[1]['fine_no_EGF_states'][58,2]=1e-9
    report=audit(review,values)
    assert not report['passed'] and report['ATP_contrast_balance_max_absolute_M']>1e-12
    for label,index,value in (('coarse_zero',27,1e-30),('fine_EGF_1nM',59,float('nan'))):
        changed=packet(review);changed[1][label+'_states'][index,2]=value
        with pytest.raises(ValueError):audit(review,changed)


def test_original29_parent_comparison_keeps_meter_mol_separate_from_M(review):
    values=packet(review);values[5]['fine_EGF_1nM_states'][28]*=1e9
    report=audit(review,values)
    assert not report['passed'] and report['parent_meter_max_scaled']>1
    assert report['parent_first28_max_scaled']==0.


def test_direct_parent_rate_values_require_finite_registered_arrays(review):
    values=packet(review)
    for key,value in values[5].items():
        if key.endswith('_rates'):value[:]=float('nan')
    with pytest.raises(ValueError,match='FINITE'):audit(review,values)


def test_parent_rate_discrepancy_is_descriptive_not_an_added_gate(review):
    values=packet(review);values[5]['coarse_baseline_rates'][0,2]=1e-3
    report=audit(review,values)
    assert report['parent_rate_max_scaled']>1 and report['passed']
    assert report['parent_rate_discrepancy_is_diagnostic_only'] is True


def test_branch_carries_29_bits_and_resets8_positive_zero_bits(review):
    values=packet(review);values[1]['coarse_baseline_states'][27,-1]=-0.;values[1]['coarse_zero_states'][27,0]=-0.
    for case in review.SOURCE_CASES:
        values[1]['coarse_'+case+'_states'][27,0]=-0.;values[1]['coarse_'+case+'_states'][56,0]=-0.
    assert audit(review,values)['passed']
    values=packet(review);values[1]['coarse_no_EGF_states'][58,0]=-0.
    with pytest.raises(ValueError,match='RESET'):audit(review,values)


def test_rate_and_q_binary_bits_carry_and_false_source_never_promote(review):
    values=packet(review);values[1]['coarse_no_EGF_rates'][0,0]=-0.
    with pytest.raises(ValueError,match='RATE_BINARY64'):audit(review,values)
    values=packet(review);values[1]['coarse_no_EGF_q'][0,0]+=1e-20
    with pytest.raises(ValueError,match='Q_BINARY64'):audit(review,values)
    values=packet(review);values[1]['fine_zero_states'][27,0]=-0.
    with pytest.raises(ValueError,match='CARRY'):audit(review,values)
    assert not audit(review,packet(review),source_passed=False)['passed']


def test_partial_rate_and_q_prefix_is_retained_without_complete_replay(review):
    values=list(packet(review));model,arrays,segments,amounts,curves,parent=values
    arrays={name:value for name,value in arrays.items() if name in ('initial','shared_recipe','source_request') or name.startswith('coarse_baseline_')}
    arrays['coarse_baseline_rates']=arrays['coarse_baseline_rates'][:,:3]
    arrays['coarse_baseline_q']=arrays['coarse_baseline_q'][:,:5]
    segments=copy.deepcopy(segments[:1]);segments[0].update(rate_columns=3,q_columns=5)
    values=[model,arrays,segments,amounts,curves,parent]
    report=audit(review,values,source_passed=False)
    assert not report['passed'] and not report['replay_complete']
    assert report['rate_columns_replayed']==3 and report['q_columns_replayed']==5


def test_strict_C_F_array_shapes_namespace_crc_and_dtype(review):
    model,arrays,*_=packet(review)
    fortran={name:np.asfortranarray(value) if value.ndim==2 else value.copy() for name,value in arrays.items()}
    views=review.read_npz(archive(fortran),state_count=66,complete=True)
    assert views['coarse_zero_states']['fortran'] is True
    np.testing.assert_array_equal(review.numeric(views['coarse_zero_states']),arrays['coarse_zero_states'])
    for changed in (dict(arrays,unregistered=np.array([1.])),dict(arrays,initial=np.zeros(37)),
        dict(arrays,initial=np.array([True]*29))):
        with pytest.raises(ValueError):review.read_npz(archive(changed),state_count=66,complete=True)
    with pytest.raises((ValueError,zipfile.BadZipFile)):review.read_npz(archive(arrays)[:-4],state_count=66,complete=True)
    with pytest.raises(ValueError):review.read_npz(archive(arrays)+b'tail',state_count=66,complete=True)


@pytest.mark.parametrize('method',(zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED))
def test_compressed_junk_is_rejected_before_NPY_decode(review,monkeypatch,method):
    payload=archive({'initial':np.zeros(29)},method=method)
    central=payload.index(b'PK\x01\x02');end=payload.index(b'PK\x05\x06');header=struct.unpack_from('<4s5H3I2H',payload)
    stop=30+header[9]+header[10]+header[7];changed=bytearray(payload[:stop]+b'JUNK'+payload[stop:])
    struct.pack_into('<I',changed,18,header[7]+4);struct.pack_into('<I',changed,central+4+20,header[7]+4)
    struct.pack_into('<I',changed,end+4+16,central+4)
    called=[];monkeypatch.setattr(review,'npy_view',lambda *args:called.append(True))
    with pytest.raises(ValueError):review.read_npz(bytes(changed),state_count=66)
    assert called==[]


@pytest.mark.parametrize('mode,size',((0o010600,8),(0o120777,8),(0o100600,1048577)))
def test_public_JSON_kind_and_size_precede_body_reads(review,monkeypatch,mode,size):
    class FakePath:
        def __truediv__(self,name):return self
        def resolve(self):return self
        def lstat(self):return SimpleNamespace(st_mode=mode,st_size=size,st_nlink=1)
        def open(self,*args,**kwargs):raise AssertionError('unauthorized body read')
    monkeypatch.setattr(review,'ROOT',FakePath())
    with pytest.raises(ValueError):review.read('models/frozen.json')


def test_resource_credit_is_current17_only_and_receipt_pair_cap_is_inclusive(review,monkeypatch):
    import resource
    import shutil
    present={review.SELF:100,review.TEST:100};outside={'runs/dusp6_continuous_metabolism_v1/raw.npz':47869,'unregistered':37,'scripts/inspect_bouhaddou2018_corrected_code_directory_v1.py':4096}
    class File:
        def __init__(self,name,width):self.name=name;self.width=width
        def is_file(self):return True
        def stat(self):return SimpleNamespace(st_size=self.width)
        def relative_to(self,root):return self
        def as_posix(self):return self.name
    class Tree:
        def rglob(self,pattern):return [File(name,width) for name,width in {**present,**outside}.items()]
    monkeypatch.setattr(review,'ROOT',Tree());monkeypatch.setattr(review,'phase_inventory',lambda:present)
    monkeypatch.setattr(review,'identity',lambda name:{'sha256':review.POLICY_SHA})
    policy={'maximum_project_path_visible_bytes':2000000,'minimum_filesystem_free_bytes':1000,
        'reserved_future_output_bytes':200,'new_private_caches':{'other':300},
        'open_phases':{review.PHASE:{'remaining_bytes':1048576},'other':{'remaining_bytes':524288}},
        review.PHASE+'_scope':{'phase_files':list(review.PHASE_FILES),'maximum_complete_bytes':1048576,'partition':review.PARTITION}}
    monkeypatch.setattr(review,'read',lambda name:policy)
    monkeypatch.setattr(review,'Path',lambda name:SimpleNamespace(read_text=lambda:'MemAvailable: 9000000 kB\n'))
    monkeypatch.setattr(shutil,'disk_usage',lambda root:SimpleNamespace(free=5000000))
    monkeypatch.setattr(resource,'getrusage',lambda who:SimpleNamespace(ru_utime=0,ru_stime=0,ru_maxrss=1))
    monkeypatch.setattr(review.os,'sched_getaffinity',lambda pid:{0})
    observed=review.resources(pending=100)
    assert observed['project_upper']==sum(outside.values())+1048576+524288+200+300
    with pytest.raises(ValueError,match='COMPONENT_PENDING_CAP'):review.resources(pending=126777)


def test_saved_verdict_cannot_promote_false_source_or_claim_continuous_certification(review):
    record={'failure':None,'published_state_columns':140,'rate_columns_replayed':140,'q_columns_replayed':140,
        'independent_scope':'saved_grid_only','individual_continuous_integrals_certified':False,
        'offgrid_zero_interpolation_certified':False,'contrast_reference':'jointly_integrated_paired_zero',
        'external_zero_interpolation_used':False,'paired_zero_rate_vectors_recomputed':80,'constant_coordinate_values_verified':1100}
    flags=('source_stage_passed','replay_complete','numerical_criteria_passed','preservation_passed',
        'whole_recipe_verified','source_request_verified','parameter_source_copy_verified','source_claims_verified',
        'reader_and_source_origins_verified','parent_acceptance_verified','parent_comparison_verified','paired_zero_grid_verified','constant_core_coordinates_verified')
    record.update(dict.fromkeys(flags,True))
    assert review.verdict(record)['passed'] is True
    for name in flags:
        assert review.verdict(dict(record,**{name:False}))['passed'] is False
    assert review.verdict(dict(record,individual_continuous_integrals_certified=True))['passed'] is False
    failed=review.verdict(dict(record,source_stage_passed=False))
    assert failed['preservation_passed'] is True and failed['passed'] is False


def test_unacquired_baseline_is_lazy_and_all_acquired_checks_are_attempted(review):
    calls=[]
    def reader():calls.append('forbidden');return {}
    with pytest.raises(ValueError):review.unchanged(None,reader)
    assert calls==[]
    def failed():calls.append('failed');raise ValueError('manufactured')
    def later():calls.append('later');return True
    flags,errors=review.postchecks({'first':failed,'second':later})
    assert flags=={'first':False,'second':True} and set(errors)=={'first'} and calls==['failed','later']


def test_receipt_overflow_keeps_complete_candidate_hash_and_prior_failure(review):
    record={'schema':'test','passed':False,'failure':{'code':'EARLIER'},'padding':'x'*9000,
        'independent_scope':'saved_grid_only','individual_continuous_integrals_certified':False,
        'offgrid_zero_interpolation_certified':False}
    body=review.encoded(record);small=review.strict_json(review.bounded_result(record))
    assert small['passed'] is False and small['pre_publication_failure']==record['failure']
    assert small['candidate_sha256']==review.sha(body) and small['candidate_bytes']==len(body)
    assert small['individual_continuous_integrals_certified'] is False


def test_metadata_is_lazy_and_contains_exact37_state_scope_and_execution_order(review,monkeypatch):
    import builtins
    original=builtins.__import__
    def guard(name,*args,**kwargs):
        if name=='numpy' or name.startswith('numpy.'):raise AssertionError('fresh numerical import in metadata')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guard)
    model=packet(review)[0]
    monkeypatch.setattr(review,'static_names',lambda:(model['state_names'],model['rate_names']))
    monkeypatch.setattr(review,'shared_metadata',lambda:{'numpy':{},'scipy':{}})
    contract=review.metadata_contract();profile=review.profile_contract()
    assert contract['initial_state_rows']==29 and contract['protocol']['loaded_states']==66
    assert contract['state_order'][-8:]==list(review.LEDGER_NAMES)
    assert profile['protocol']['execution_order']==list(review.EXECUTION_ORDER)
    assert len(contract['parent_RAW_numeric_readset'])==37
    assert len(review.FIXED_PINS)==41 and len(review.INPUTS)==len(set(review.INPUTS))==46
    assert len(review.PHASE_FILES)==len(set(review.PHASE_FILES))==17
    assert contract['individual_continuous_integrals_certified'] is contract['offgrid_zero_interpolation_certified'] is False


def test_unregistered_approval_cannot_trigger_any_selected_file_read(review,monkeypatch):
    plan={'status':'FROZEN','input_sha256':{name:review.FIXED_PINS.get(name,'a'*64) for name in review.INPUTS},
        'approval_sha256':{review.PEER:'b'*64,review.ROOT_REVIEW:'c'*64,'../unregistered':'d'*64}}
    calls=[];monkeypatch.setattr(review,'identity',lambda name:calls.append(name))
    with pytest.raises(ValueError):review.authenticate(plan,'f'*64,'e'*64)
    assert calls==[]


def parent_records(review):
    final,result,saved_path,exit_path,closure_path=review.PARENT_PUBLIC;pins=review.FIXED_PINS
    saved={'schema':'dusp6_continuous_metabolism_saved_review_v1','protocol_sha256':pins[final],
        'source_result_sha256':pins[result],'producer_sha256':review.OLD_REVIEW_SHA,'failure':None,
        'new_solver_calls':0,'published_state_columns':140,'rate_columns_replayed':140,'q_columns_replayed':140}
    for name in ('passed','source_stage_passed','source_stage_accepted','preservation_passed','replay_complete',
        'complete_protocol_replayed','numerical_criteria_passed','whole_recipe_verified','source_request_verified',
        'source_claims_verified','parameter_source_copy_verified','reader_and_source_origins_verified'):saved[name]=True
    monitor={'schema':'dusp6_continuous_metabolism_exit_v1','passed':True,'protocol_sha256':pins[final],
        'source_result_sha256':pins[result],'saved_review_sha256':pins[saved_path],'source_stage_passed':True,
        'saved_review_passed':True,'owned_descendants_remaining_at_exit':[],'stop_reason':None}
    closure={'schema':'dusp6_continuous_metabolism_preservation_v1','phase':'dusp6_continuous_metabolism_v1',
        'protocol_sha256':pins[final],'source_sha256':pins[result],'saved_review_sha256':pins[saved_path],
        'monitor_sha256':pins[exit_path],'raw_artifact':copy.deepcopy(review.PARENT_RAW),'future_writes':0,
        'original_native_source_stage_passed':False,'source_dataset_admission_sha256':pins[review.SOURCE_PUBLIC[1]]}
    for name in ('preservation_passed','source_stage_passed','saved_review_passed','external_monitor_passed',
        'numerical_criteria_passed','source_and_saved_library_audits_passed'):closure[name]=True
    return saved,monitor,closure


def test_parent_accepted_metadata_links_all_three_receipts_without_array_reads(review):
    records=parent_records(review);original=copy.deepcopy(records)
    qualified=review.qualify_parent(*records)
    assert qualified['raw']==review.PARENT_RAW and records==original
    for index,key in ((0,'passed'),(1,'saved_review_passed'),(2,'source_and_saved_library_audits_passed')):
        changed=copy.deepcopy(records);changed[index][key]=False
        with pytest.raises(ValueError):review.qualify_parent(*changed)
    changed=copy.deepcopy(records);changed[2]['raw_artifact']['sha256']='0'*64
    with pytest.raises(ValueError):review.qualify_parent(*changed)


def assessment(review,audit):
    fields=('metabolic_precision','state_max_scaled','rate_max_scaled','meter_precision_max_scaled',
        'four_pool_drift_max_scaled','extended_formal_P_drift_max_scaled','meter_vs_source_quad_max_scaled',
        'meter_cumulative_source_max_scaled','parent_first28_max_scaled','parent_meter_max_scaled','parent_rate_max_scaled',
        'ATP_contrast_balance_max_absolute_M','ATP_ledger_diagnostics','source_precision','source_precision_is_separate','paired_zero_checks')
    published={name:copy.deepcopy(audit[name]) for name in fields};published['passed']=audit['numerical_criteria_passed']
    published['source_precision_max_absolute_M']={a:{case:row['first28_states_max_absolute_M']
        for case,row in rows.items()} for a,rows in audit['source_precision'].items()}
    for name in ('ATP_contrasts_vs_own_zero','ATP_contrasts_vs_paired_zero','paired_zero_reference_drift'):
        published[name]={case:{**row,
            'rule':'abs(fine_delta)>abs(fine_delta-coarse_delta) and same nonzero sign',
            'error_bound_or_required_amplitude_claimed':False} for case,row in audit[name].items()}
    return published


def test_published_assessment_binds_every_paired_grid_field(review):
    reconstructed=audit(review,packet(review));published=assessment(review,reconstructed)
    differences=review.verify_assessment(published,reconstructed)
    assert differences['paired_zero_checks_independently_replayed'] is True
    changed=copy.deepcopy(published);changed['ATP_ledger_diagnostics']['no_EGF']['fine_contributions_M'][0][2]=1e-30
    with pytest.raises(ValueError):review.verify_assessment(changed,reconstructed)
    changed=copy.deepcopy(published);changed['ATP_ledger_diagnostics']['no_EGF']['direct_debit_empirically_resolved'][0]=0
    with pytest.raises(ValueError):review.verify_assessment(changed,reconstructed)
    changed=copy.deepcopy(published);changed['paired_zero_checks']['rate_max_scaled']=1.
    with pytest.raises(ValueError):review.verify_assessment(changed,reconstructed)


def test_only_pool_P_published_scalar_comparison_has_declared_roundoff_allowance(review):
    reconstructed=audit(review,packet(review));published=assessment(review,reconstructed)
    published['four_pool_drift_max_scaled']+=5e-7
    assert review.verify_assessment(published,reconstructed)
    published['four_pool_drift_max_scaled']+=1e-6
    with pytest.raises(ValueError):review.verify_assessment(published,reconstructed)


def main_fixture(review,monkeypatch,case):
    import resource
    # The outer fixture process retains its stricter15s hard limit. Exercise
    # requested main limits without trying to raise that inherited ceiling.
    monkeypatch.setattr(resource,'setrlimit',lambda *args:None)
    values=packet(review);model,arrays,segments,amounts,curves,parent=values
    reconstructed=audit(review,values);model.update(parameters={'toy':1.},expressions={})
    plan={'input_sha256':{name:review.FIXED_PINS.get(name,'a'*64) for name in review.INPUTS},
        'approval_sha256':{review.PEER:'b'*64,review.ROOT_REVIEW:'c'*64},'metadata_contract_sha256':'d'*64}
    source={'passed':case!='source_false','failure':{'code':'MANUFACTURED_SOURCE_FAILURE'} if case=='source_false' else None,
        'scope':'solver_integrated_contrast_ledgers','contrast_reference':'jointly_integrated_paired_zero',
        'external_zero_interpolation_used':False,'constant_core_coordinates_eliminated':True,
        'internal_state_counts':{'control':24,'loaded':56},'individual_continuous_integrals_certified':False,
        'offgrid_zero_interpolation_certified':False,
        'reduction_proof':{'coordinates':list(review.CONSTANT_CORE_COORDINATES),'zero_rows_verified':True,
            'no_forcing_verified':True,'auxiliary_coordinates_eliminated':0},'nominal_parameters':{'toy':1},'segments':segments,
        'assessment':assessment(review,reconstructed),'loaded_origins':{},'library_snapshot_before':{},
        'preservation_checks':dict.fromkeys(('public','source','parent','libraries','raw','resources','whole_wall'),True)}
    source.update(dict.fromkeys(('all_inputs_unchanged_after','source_unchanged_after',
        'parent_reference_unchanged_after','libraries_unchanged_after'),True))
    new_body=archive(arrays);old_body=archive(parent)
    raw={'present':True,'bytes':len(new_body),'sha256':review.sha(new_body),'mode':384}
    parent_raw={'path':review.PARENT_RAW['path'],'bytes':len(old_body),'sha256':review.sha(old_body),'mode':384}
    qualified={'raw':parent_raw};calls=[];memory={}
    monkeypatch.setattr(review,'TARGET_VOLUME',2.)
    monkeypatch.setattr(review,'read',lambda name:plan)
    monkeypatch.setattr(review,'identity',lambda name:{'bytes':10,'sha256':plan['input_sha256'].get(name,'e'*64)})
    def authenticate(*args):
        if case=='early_auth':raise ValueError('PUBLIC_GATE_FAILED')
        return {'public':{'bytes':10,'sha256':'f'*64}},source
    monkeypatch.setattr(review,'authenticate',authenticate)
    monkeypatch.setattr(review,'resources',lambda *args,**kwargs:{})
    monkeypatch.setattr(review,'parent_admission',lambda:qualified)
    def snapshot(*args):calls.append('parent');return parent_raw
    monkeypatch.setattr(review,'parent_snapshot',snapshot)
    monkeypatch.setattr(review,'raw_snapshot',lambda source:raw)
    monkeypatch.setattr(review,'read_payload',lambda name,expected:new_body if name==review.RAW else old_body)
    def native_snapshot(*args):calls.append('native');return {}
    io_helpers={'source_admission':lambda plan:{'identities':{},'admission_sha256':'1'*64},
        'source_snapshot':native_snapshot,'library_snapshot':lambda packages:({},{}),
        'origin_membership':lambda *args:{'manufactured':True},
        'source_projection':lambda admitted:(curves,amounts,{'manufactured':'request'}),
        'recipe_from_sources':lambda:{'manufactured':'recipe'},'primary_model':lambda:model}
    monkeypatch.setattr(review,'read_only_helpers',lambda:io_helpers)
    monkeypatch.setattr(review,'shared_metadata',lambda:{})
    monkeypatch.setattr(review,'rate_replayer',lambda model:lambda state:{name:0. for name in model['rate_names']})
    monkeypatch.setattr(review,'metadata_contract',lambda:{'manufactured':True})
    monkeypatch.setattr(review,'write_review',lambda body:memory.setdefault(review.OUTPUT,body))
    if case=='malformed_raw':
        monkeypatch.setattr(review,'read_payload',lambda name,expected:b'broken' if name==review.RAW else old_body)
    return source,memory,calls


def test_RAM_main_binds_full_grid_receipt_and_never_calls_a_solver(review,monkeypatch):
    source,memory,calls=main_fixture(review,monkeypatch,'success');before=copy.deepcopy(source)
    assert review.main('f'*64,'e'*64) is True
    record=review.strict_json(memory[review.OUTPUT])
    assert record['passed'] and record['replay_complete'] and record['parent_acceptance_verified']
    assert record['new_solver_calls']==0 and record['independent_scope']=='saved_grid_only'
    assert record['individual_continuous_integrals_certified'] is record['offgrid_zero_interpolation_certified'] is False
    assert source==before and calls.count('parent')==calls.count('native')==2


@pytest.mark.parametrize('case',('early_auth','source_false','malformed_raw'))
def test_RAM_main_failure_durability_lazy_gates_and_no_promotion(review,monkeypatch,case):
    _,memory,calls=main_fixture(review,monkeypatch,case)
    assert review.main('f'*64,'e'*64) is False
    record=review.strict_json(memory[review.OUTPUT]);assert record['passed'] is False
    if case=='early_auth':assert calls==[] and record['preservation_passed'] is False
    else:assert record['preservation_passed'] is True
    if case=='malformed_raw':assert record['replay_complete'] is False and record['failure']


def test_paired_zero_has_independent_precision_pools_and_standalone_gates(review):
    values=packet(review);report=audit(review,values)
    checks=report['paired_zero_checks']
    assert checks['passed'] and checks['auxiliaries_numeric_zero_verified']
    assert checks['external_zero_interpolation_used'] is False
    for field in ('state_max_scaled','rate_max_scaled','four_pool_drift_max_scaled',
        'extended_formal_P_drift_max_scaled','vs_standalone_first28_max_scaled','vs_standalone_meter_max_scaled'):
        assert checks[field]<=1
    changed=packet(review);changed[1]['fine_no_EGF_states'][29,2]+=1e-2
    report=audit(review,changed)
    assert not report['passed'] and report['paired_zero_checks']['vs_standalone_first28_max_scaled']>1
    changed=packet(review);changed[1]['coarse_no_EGF_states'][57,2]=1e-40
    with pytest.raises(ValueError,match='PAIRED_ZERO_AUXILIARIES'):audit(review,changed)


def test_paired_balance_does_not_silently_substitute_standalone_zero(review):
    values=packet(review)
    for accuracy in ('coarse','fine'):
        states=values[1][accuracy+'_no_EGF_states'];states[29,1:]+=5e-13
    report=audit(review,values)
    assert report['passed'] and report['ATP_contrast_balance_max_absolute_M']>0
    assert report['ATP_contrasts_vs_own_zero']['no_EGF']['fine_delta_M'][1]!=report['ATP_contrasts_vs_paired_zero']['no_EGF']['fine_delta_M'][1]
    assert report['paired_zero_reference_drift']['no_EGF']['fine_delta_M'][1]>0
    values=packet(review)
    for accuracy in ('coarse','fine'):
        # Loaded ATP is unaltered; the paired reference itself creates the
        # imbalance. The standalone comparator alone would hide it.
        values[1][accuracy+'_no_EGF_states'][29,1:]+=2e-12
    report=audit(review,values)
    assert not report['passed'] and report['ATP_contrast_balance_max_absolute_M']>1e-12


def test_both_initial_blocks_are_exact_own_baseline_copies(review):
    values=packet(review);values[1]['coarse_no_EGF_states'][29,0]=np.nextafter(1.,2.)
    with pytest.raises(ValueError,match='PAIRED_ZERO_INITIAL29_BITS'):audit(review,values)


def test_new_NPY_decoder_admits_only_declared66_shape_and_strict_bool_order(review):
    values=packet(review);arrays=values[1]
    views=review.read_npz(archive(arrays),state_count=66,complete=True)
    assert views['coarse_no_EGF_states']['shape']==(66,10)
    assert views['coarse_baseline_states']['shape']==(29,20)
    changed=dict(arrays);changed['coarse_zero_states']=np.zeros((66,10))
    with pytest.raises(ValueError,match='REGISTERED_PREFIX_SHAPE'):review.read_npz(archive(changed),state_count=66)
    changed=dict(arrays);changed['coarse_no_EGF_states']=np.zeros((29,10))
    with pytest.raises(ValueError,match='REGISTERED_PREFIX_SHAPE'):review.read_npz(archive(changed),state_count=66)
    stream=io.BytesIO();np.save(stream,np.zeros((66,10)),allow_pickle=False)
    original=stream.getvalue();header_length=struct.unpack_from('<H',original,8)[0]
    bad=original[:10]+original[10:10+header_length].replace(b'False',b'0    ')+original[10+header_length:]
    with pytest.raises(ValueError):review.npy_view(bad)


def test_full_V2_forecast_and_late66_prefix_remain_bounded(review):
    values=list(packet(review));arrays=values[1]
    arrays['shared_recipe']=np.zeros(65536,dtype='u1');arrays['source_request']=np.zeros(16384,dtype='u1')
    body=archive(arrays,zipfile.ZIP_STORED)
    views=review.read_npz(body,state_count=66,complete=True)
    assert len(body)<=185704 and sum(entry.file_size for entry in zipfile.ZipFile(io.BytesIO(body)).infolist())<=172648
    partial=packet(review);partial_arrays={name:value for name,value in partial[1].items()
        if name in ('initial','shared_recipe','source_request') or name in {row['label']+'_'+kind for row in partial[2][:5] for kind in ('times','states','rates','q')}}
    partial_arrays['coarse_no_EGF_states']=partial_arrays['coarse_no_EGF_states'][:,:3]
    partial_arrays['coarse_no_EGF_times']=partial_arrays['coarse_no_EGF_times'][:3]
    partial_arrays['coarse_no_EGF_rates']=partial_arrays['coarse_no_EGF_rates'][:,:1]
    partial_arrays['coarse_no_EGF_q']=partial_arrays['coarse_no_EGF_q'][:,:2]
    partial=list(partial);partial[1]=partial_arrays;partial[2]=copy.deepcopy(partial[2][:5])
    partial[2][-1].update(state_shape=[66,3],internal_state_shape=[56,3],rate_columns=1,q_columns=2)
    report=audit(review,partial,source_passed=False)
    assert not report['passed'] and not report['replay_complete']
    assert report['published_state_columns']==63 and report['rate_columns_replayed']==61 and report['q_columns_replayed']==62


def test_paired_rate_and_pool_checks_are_independent_hard_gates(review):
    values=packet(review);values[1]['coarse_no_EGF_states'][39,2]+=1e-5
    model,arrays,segments,amounts,curves,parent=values
    replay=lambda state:{name:float(state['other0']-1.) if name=='HK1' else 0. for name in model['rate_names']}
    report=review.audit_grid(review.read_npz(archive(arrays),state_count=66,complete=True),segments,model,amounts,curves,
        review.read_npz(archive(parent),state_count=29,complete=True),volume=2.,replay_rates=replay,source_passed=True)
    assert report['paired_zero_checks']['rate_max_scaled']>1 and report['rate_max_scaled']==0
    assert report['paired_zero_checks']['vs_standalone_first28_max_scaled']<=1 and not report['passed']
    values=packet(review)
    for accuracy in ('coarse','fine'):values[1][accuracy+'_no_EGF_states'][35,2]+=1e-6
    report=audit(review,values)
    assert report['paired_zero_checks']['four_pool_drift_max_scaled']>1 and not report['passed']
    assert report['paired_zero_checks']['state_max_scaled']==0 and report['paired_zero_checks']['vs_standalone_first28_max_scaled']<=1


def test_paired_precision_and_pools_include_shared_standalone_controls(review):
    values=packet(review);values[1]['coarse_baseline_states'][6,2]+=1e-6
    report=audit(review,values)
    assert report['paired_zero_checks']['four_pool_drift_max_scaled']==report['four_pool_drift_max_scaled']>1
    assert report['paired_zero_checks']['state_max_scaled']==report['state_max_scaled']>0


def test_failed_V1_public_history_keeps_all_original_verdicts_false(review):
    paths=review.FAILED_V1_PUBLIC;pins=review.FIXED_PINS
    prior={'passed':False,'source_stage_passed':False,'numerical_criteria_passed':False,
        'preservation_passed':True,'replay_complete':True}
    closed=dict(prior,schema='dusp6_atp_contrast_ledger_preservation_v1',saved_review_passed=False,
        external_monitor_passed=False,protocol_sha256=pins[paths[0]],source_sha256=pins[paths[1]],
        saved_review_sha256=pins[paths[2]],failed_metric='ATP_contrast_balance_max_absolute_M',registered_limit_M=1e-12)
    assert review.qualify_failed_v1(prior,closed)['source_stage_passed'] is False
    for changed in (dict(prior,passed=True),dict(prior,preservation_passed=False)):
        with pytest.raises(ValueError):review.qualify_failed_v1(changed,closed)
    with pytest.raises(ValueError):review.qualify_failed_v1(prior,dict(closed,source_sha256='0'*64))


def test_all_five_clamp_rows_and_forcing_exclusion_are_bound(review):
    values=packet(review)
    assert audit(review,values)['constant_core_coordinates_verified'] is True
    for name in review.CONSTANT_CORE_COORDINATES:
        changed=packet(review);row=changed[0]['state_names'].index(name)
        matrix=[list(item) for item in changed[0]['stoichiometry']];matrix[row][0]=1
        changed[0]['stoichiometry']=matrix
        with pytest.raises(ValueError,match='CONSTANT_ZERO_ROW'):audit(review,changed)


def test_constant_bits_cover_every_primary_and_paired_grid_coordinate(review):
    original=packet(review);report=audit(review,original)
    assert report['constant_core_coordinates_verified'] and report['constant_coordinate_values_verified']==1100
    index=original[0]['state_names'].index('F26BP')
    for label,offset in (('coarse_baseline',0),('fine_zero',0),('coarse_no_EGF',0),('fine_EGF_1nM',29)):
        changed=packet(review);changed[1][label+'_states'][offset+index,2]=np.nextafter(1.,2.)
        with pytest.raises(ValueError,match='CONSTANT_COORDINATE_BITS'):audit(review,changed)


def test_clamp_positive_and_negative_zero_are_not_interchangeable(review):
    values=list(packet(review));model,arrays,segments,amounts,curves,parent=values
    index=model['state_names'].index('F26BP');model['initial']['F26BP']=-0.
    for collection in (arrays,parent):
        collection['initial'][index]=-0.
        for name,array in collection.items():
            if name.endswith('_states'):
                array[index,:]=-0.
                if array.shape[0]==66:array[29+index,:]=-0.
    assert audit(review,values)['constant_core_coordinates_verified']
    arrays['fine_EGF_1nM_states'][29+index,2]=0.
    with pytest.raises(ValueError,match='CONSTANT_COORDINATE_BITS'):audit(review,values)


def test_partial_expanded_prefix_never_claims_full_clamp_verification(review):
    values=list(packet(review));values[2]=copy.deepcopy(values[2][:1])
    wanted={'initial','shared_recipe','source_request',*('coarse_baseline_'+field for field in ('times','states','rates','q'))}
    values[1]={name:array for name,array in values[1].items() if name in wanted}
    report=audit(review,values,source_passed=False)
    assert report['constant_coordinate_values_verified']==100
    assert report['constant_core_coordinates_verified'] is False and not report['replay_complete']


def test_failed_v2_partial_history_is_not_promoted_to_a_complete_dataset(review):
    paths=review.FAILED_V2_PUBLIC;pins=review.FIXED_PINS
    prior={'schema':'dusp6_atp_contrast_ledger_saved_review_v2','protocol_sha256':pins[paths[0]],
        'source_result_sha256':pins[paths[1]],'passed':False,'source_stage_passed':False,
        'numerical_criteria_passed':False,'replay_complete':False,'preservation_passed':True,
        'all_published_rows_replayed':True,'published_state_columns':80,'rate_columns_replayed':80,
        'q_columns_replayed':80,'paired_zero_rate_vectors_recomputed':20}
    closed={'schema':'dusp6_atp_contrast_ledger_preservation_v2','protocol_sha256':pins[paths[0]],
        'source_sha256':pins[paths[1]],'saved_review_sha256':pins[paths[2]],'preservation_passed':True,
        'all_published_rows_replayed':True,'complete_metabolic_solves':6,'attempted_metabolic_solves':7,
        'published_observations':80,'RAW_members':27,'paired_zero_rate_vectors_recomputed':20,'future_writes':0}
    closed.update(dict.fromkeys(('source_stage_passed','saved_review_passed','external_monitor_passed',
        'numerical_criteria_passed','replay_complete','paired_zero_grid_verified','ATP_balance_assessed'),False))
    qualified=review.qualify_failed_v2(prior,closed)
    assert qualified['replay_complete'] is False and qualified['all_published_rows_replayed'] is True
    for changed in (dict(prior,replay_complete=True),dict(prior,q_columns_replayed=79)):
        with pytest.raises(ValueError):review.qualify_failed_v2(changed,closed)
    for changed in (dict(closed,RAW_members=28),dict(closed,source_sha256='0'*64)):
        with pytest.raises(ValueError):review.qualify_failed_v2(prior,changed)
