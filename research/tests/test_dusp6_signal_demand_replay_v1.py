"""Manufactured source packets, event transactions and solver returns only."""
from fractions import Fraction
import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('dusp6_driver', ROOT/'scripts/run_dusp6_signal_demand_replay_v1.py')
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def layout():
    return {'times_seconds': [0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.],
        'condition_labels': ['no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight',
            'EGF_1nM_SPRY2_TCoff','EGF_1nM_SPRY2_TCoff_tight'],
        'state_labels': ['synthetic_%02d' % i for i in range(43)],
        'event_labels': ['PTEN_RNA','PTEN_protein','DUSP6_RNA','DUSP6_protein','SPRY2_RNA','SPRY2_protein'],
        'reaction_labels': ['vTC102','vTL102','vTC92','vTL92','vTC68','vTL68'],
        'product_labels': ['m_PTEN','PTEN','m_DUSP6','MKP3','m_SPRY2','Sp']}


def source_packet(change=None):
    identities = layout()
    births = np.zeros((6,10,6), dtype='<f8')
    for case in range(6): births[case,:,3] = np.arange(10)*2.**(-90+case)
    # Unselected numeric payloads are poison: metadata inspection must not turn
    # into an all-state/rate value reader, nor decode the excluded two cases.
    births[4:,:,:] = np.nan
    for event in (0,1,2,4,5): births[:4,:,event] = np.nan
    values = {'states': np.full((6,10,43),np.nan), 'births': births,
        'rates': np.full((6,10,6),np.nan), 'times': np.asarray(identities['times_seconds'],dtype='<f8'),
        'condition_ids': np.arange(6,dtype='u1'), 'state_ids': np.arange(43,dtype='<u2'),
        'event_ids': np.arange(6,dtype='u1')}
    for name in ('condition_labels','state_labels','event_labels','reaction_labels','product_labels'):
        strings = identities[name]; values[name] = np.asarray(strings,dtype='S'+str(max(map(len,strings))))
    if change: change(values)
    stream=io.BytesIO(); np.savez(stream,**values); payload=stream.getvalue()
    return payload, identities, {'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}


def test_source_selects_only_converted_dusp6_amounts_and_all36_exact_differences():
    payload, identities, sealed = source_packet()
    selected = driver.select_source(payload, identities, sealed)
    assert selected['selected_values'] == 40 and len(selected['interval_amounts']) == 4
    assert selected['times_minutes'] == [0.,6.,12.,30.,60.,120.,240.,480.,960.,1440.]
    for case, rows in enumerate(selected['interval_amounts']):
        assert rows == [Fraction.from_float(2.**(-90+case))]*9
    assert selected['births'][0][1] == 2.**-90  # No extra V or1e-9 conversion.
    assert selected['source_units'] == 'already_converted_cumulative_mol'


@pytest.mark.parametrize('alter', ['label','time','negative','nonfinite','shape','namespace','checksum'])
def test_source_identity_encoding_and_negative_intervals_fail_whole(alter):
    def change(values):
        if alter=='label': values['event_labels'][3]=b'PTEN_protein'
        if alter=='time': values['times'][1]=361.
        if alter=='negative': values['births'][0,4,3]=0.
        if alter=='nonfinite': values['births'][0,4,3]=np.inf
        if alter=='shape': values['births']=values['births'][:,:,:5]
        if alter=='namespace': values['extra']=np.zeros(1)
    payload, identities, sealed=source_packet(change)
    if alter=='checksum': sealed['sha256']='0'*64
    with pytest.raises(ValueError): driver.select_source(payload,identities,sealed)


def recipe_fixture():
    amino={aa:(aa+'_free',aa+'_charged',aa+'_empty','synthetic') for aa in driver.AA}
    currencies={name:(name+'_c','synthetic') for name in ('ATP','AMP','PPi','GTP','GDP','Pi','water','proton')}
    rows=[]
    for aa in driver.AA:
        free,charged,empty,_=amino[aa]
        rows.append({'aa':aa,'charged_id':charged,'empty_id':empty,'producers':[{
            'native_charger':True,'reaction':'charge_'+aa,'direction':'forward','boundary':False,
            'charged_coefficient_in_direction':1,
            'stoichiometry':{free:-1,charged:1,empty:-1,currencies['ATP'][0]:-1,
                currencies['AMP'][0]:1,currencies['PPi'][0]:1}}]})
    rows[driver.AA.index('R')]['producers'].append({'native_charger':False,'reaction':'alternative_R'})
    counts=dict.fromkeys(driver.AA,0);counts['A']=381
    reference={'kind':'protein','event':'DUSP6_protein','reference':'synthetic381','length':381,
        'sequence_sha256':'a'*64,'counts':counts}
    inventory={'models':[{'model':'Human2_Ham','amino_acids':rows}]}
    return reference,amino,currencies,inventory


def test_full_charger_recipe_before_cancellation_and_no_hidden_extra_terms():
    arguments=recipe_fixture(); recipe=driver.compile_recipe(*arguments,context='Human2_Ham')
    terms=dict(recipe['net_terms']); currency=arguments[2]
    assert {n:terms[currency[n][0]] for n in currency} == {
        'ATP':-381,'AMP':381,'PPi':381,'GTP':-760,'GDP':760,'Pi':760,'water':-761,'proton':1141}
    assert len(recipe['chargers'])==20 and len(recipe['cancelled_tRNA_terms'])==40
    assert recipe['non_native_producer_pointers']==[['R','alternative_R']]
    assert len(recipe['uncancelled_terms'])>len(recipe['net_terms'])
    arguments[3]['models'][0]['amino_acids'][0]['producers'][0]['stoichiometry']['hidden_extra']=1
    with pytest.raises(ValueError): driver.compile_recipe(*arguments,context='Human2_Ham')


def fake_core():
    names=('ATP','ADP','AMP','NTP','NDP','Phosphate','NAD','NADH','Phosphocreatine','Creatine')
    names=names+tuple('inert_%02d' % i for i in range(17));rates=tuple('r%02d' % i for i in range(17))
    return SimpleNamespace(STATE_NAMES=names,RATE_NAMES=rates,
        nominal_parameters=lambda:{'synthetic':1.}, nominal_initial_state=lambda:dict.fromkeys(names,1.),
        rhs_minutes=lambda state,parameters:dict.fromkeys(names,0.),
        rates=lambda state,parameters:dict.fromkeys(rates,0.))


def test_direct_fraction_request_common_limit_zero_and_all28_coordinate_rounding():
    recipe=driver.compile_recipe(*recipe_fixture(),context='Human2_Ham')
    Pool,transact=driver.transaction_functions(); names=(*fake_core().STATE_NAMES,'PPi_accounting')
    before=[1.]*27+[0.]; before[0]=0.; before[1]=-0.
    after,receipt=driver.prepare_jump(recipe,requested=Fraction(1,10),volume=1.,
        state_order=names,concentrations=before,Pool=Pool,transact=transact,
        context={'accuracy':'coarse','case':'no_EGF','placement':'begin','interval':0})
    assert receipt['transaction']['applied_extent']=='0' and receipt['transaction']['limited'] is True
    assert receipt['transaction']['shortfall_extent']=='1/10'
    assert struct.pack('<d',after[1])==struct.pack('<d',-0.)
    assert len(receipt['jump']['delta_exact'])==len(receipt['jump']['rounding_error'])==28
    assert len(receipt['transaction']['stocks'])==6
    after,receipt=driver.prepare_jump(recipe,requested=Fraction(),volume=1.,state_order=names,
        concentrations=[1.]*27+[0.],Pool=Pool,transact=transact,context={})
    assert receipt['transaction']['full_requested_pulse_applied'] is True
    assert receipt['transaction']['applied_extent']=='0'
    with pytest.raises(ValueError):driver.prepare_jump(recipe,requested=Fraction(-1),volume=1.,
        state_order=names,concentrations=before,Pool=Pool,transact=transact,context={})


class FakeSolve:
    def __init__(self,fail_at=None):self.calls=[];self.fail_at=fail_at
    def __call__(self,derivative,span,initial,**options):
        self.calls.append((span,initial.copy(),options))
        grid=options['t_eval']; values=np.repeat(initial[:,None],len(grid),axis=1)
        success=len(self.calls)!=self.fail_at
        if not success:grid=grid[:3];values=values[:,:3]
        return SimpleNamespace(t=grid.copy(),y=values,success=success,message='synthetic',nfev=0,njev=0,nlu=0)


def execute_fixture(tmp_path,fail_at=None,zero=False):
    payload,identities,sealed=source_packet();source=driver.select_source(payload,identities,sealed)
    if zero:source['interval_amounts']=[[Fraction()]*9 for _ in range(4)]
    recipe=driver.compile_recipe(*recipe_fixture(),context='Human2_Ham')
    runtime=driver.runtime_helpers(); journal=runtime['ArrayJournal'](np,tmp_path/'owned.npz',maximum_bytes=driver.ARTIFACT_CAP)
    solver=FakeSolve(fail_at);record={'segments':[],'jumps':[]};Pool,transact=driver.transaction_functions()
    arguments=(np,solver,fake_core(),journal,record,recipe,source)
    return arguments,dict(volume=driver.TARGET_VOLUME,Pool=Pool,transact=transact,runtime=runtime),solver,record


def test_full164_solve_1336_record_144_jump_packet_and_all_axis_identity(tmp_path):
    args,kwargs,solver,record=execute_fixture(tmp_path)
    trajectories,initial,parameters,receipts,adapter=driver.execute(*args,**kwargs)
    assert len(solver.calls)==164 and len(record['segments'])==164 and len(receipts)==144
    assert sum(row['state_shape'][1] for row in record['segments'])==1336
    assert {r['placement'] for r in receipts.values()}=={'begin','end'}
    assert {r['case'] for r in receipts.values()}==set(driver.SOURCE_CASES)
    assert {r['accuracy'] for r in receipts.values()}=={'coarse','fine'}
    with np.load(tmp_path/'owned.npz',allow_pickle=False) as raw:
        assert len(raw.files)==929 and set(raw.files)==driver.complete_raw_names()
        for accuracy in ('coarse','fine'):
            baseline=raw[accuracy+'_baseline_states'][:,-1]
            assert np.array_equal(raw[accuracy+'_zero_i0_states'][:,0],baseline)
            for case in driver.SOURCE_CASES:
                first=accuracy+'_'+case+'_end_i0'
                assert np.array_equal(raw[first+'_states'][:,0],baseline)
                last=accuracy+'_'+case+'_end_i8'
                assert raw[last+'_jump_after'].shape==(28,)
                assert not np.array_equal(raw[last+'_jump_after'],raw[last+'_states'][:,-1])
    assert (tmp_path/'owned.npz').stat().st_size<=driver.ARTIFACT_CAP
    result=driver.assess(np,adapter,trajectories,initial,parameters,tmp_path/'owned.npz',receipts)
    assert result['passed'] is True and result['returned_records']==1336
    assert result['source_precision_is_separate_from_metabolic_precision'] is True


def test_matched_zero_load_restarts_and_no_request_feedback(tmp_path):
    args,kwargs,solver,record=execute_fixture(tmp_path,zero=True)
    trajectories,initial,parameters,receipts,adapter=driver.execute(*args,**kwargs)
    for accuracy in ('coarse','fine'):
        for case in driver.SOURCE_CASES:
            for placement in ('begin','end'):
                for interval in range(9):
                    assert np.array_equal(trajectories[f'{accuracy}_{case}_{placement}_i{interval}'].y,
                        trajectories[f'{accuracy}_zero_i{interval}'].y)
    assert all(r['transaction']['applied_extent']=='0' for r in receipts.values())


def test_returned_failure_is_durable_and_stops_without_rerun_or_dropping_prefix(tmp_path):
    args,kwargs,solver,record=execute_fixture(tmp_path,fail_at=13)
    with pytest.raises(ValueError):driver.execute(*args,**kwargs)
    assert len(solver.calls)==13
    label=record['segments'][-1]['label']
    with np.load(tmp_path/'owned.npz',allow_pickle=False) as raw:
        assert raw[label+'_states'].shape==(28,3) and raw[label+'_rates'].shape==(17,3)
        assert raw[label+'_times'].shape==(3,)


def test_full_packet_caps_and_false_publication_preserve_prior_failure(tmp_path):
    args,kwargs,_,record=execute_fixture(tmp_path); outcome=driver.execute(*args,**kwargs)
    with zipfile.ZipFile(tmp_path/'owned.npz') as raw:
        assert len(raw.infolist())==929
        assert sum(row.file_size for row in raw.infolist())<=driver.RAW_BOUNDS['NPZ_expanded_bytes']
        assert max(row.file_size for row in raw.infolist())<=driver.RAW_BOUNDS['NPY_expanded_bytes']
        expanded=sum(row.file_size for row in raw.infolist())
    receipts=outcome[3]
    candidate={**record,'schema':driver.PHASE+'_result','passed':True,'failure':None,
        'protocol_sha256':'a'*64,'peer_sha256':'b'*64,'metadata_contract_sha256':'c'*64,
        'input_sha256':{name:'d'*64 for name in driver.INPUTS},
        'approval_sha256':{driver.PEER_REVIEW:'e'*64,driver.ROOT_REVIEW:'f'*64},
        'nominal_parameters':{'manufactured_parameter_%03d'%i:1. for i in range(145)},
        'source_facts':{'raw':{'path':driver.SOURCE_RAW,**driver.SOURCE_RAW_IDENTITY},'selected_values':40,
            'event':'DUSP6_protein','event_column_zero_based':3,'no_extra_volume_or_nM_conversion':True,
            'source_driver_sha256':'a'*64,'recipe_sha256':'b'*64,
            'reference':outcome[3][next(iter(outcome[3]))].get('reference',{
                'event':'DUSP6_protein','reference':'synthetic381','length':381,'sequence_sha256':'a'*64}),
            'native_chargers_checked':20,'target_volume_binary64_hex':driver.TARGET_VOLUME.hex(),
            'source_amounts_are_not_physically_calibrated':True},
        'raw_artifact':{'path':driver.RAW,'bytes':1048576,'sha256':'c'*64},
        'assessment':driver.assess(np,outcome[4],outcome[0],outcome[1],outcome[2],tmp_path/'owned.npz',receipts),
        'numerical_versions':{'numpy':'2.4.6','scipy':'1.17.1'},
        'numerical_module_origins':{name:'/home/ubuntu/virtual-human-cell/.venv/lib/python3.11/site-packages/'+name+'/__init__.py'
            for name in ('numpy','scipy')},'jump_receipts_sha256':'d'*64,'full_requested_pulse_applied':True,'limited_jumps':0,
        'all_input_pins_unchanged_after':True,'source_raw_unchanged_after':True,'elapsed_seconds':123.45678901234567,
        'new_private_bytes':0,'new_HTTP_calls':0,'new_native_signaling_solves':0,'LP_calls':0,'clipping':False,
        'continuous_birth_completion_kinetics':False,'resource_feedback_to_expression':False,'timing_scenarios_are_bounds':False,
        'steady_state_claimed':False,'parameter_adoption':False,'physiological_prediction_supported':False,
        'boundary_or_gross_availability_proven':False,'contrast':driver.CONTRAST}
    for row in candidate['segments']:
        row['solver']['message']='The solver successfully reached the end of the integration interval.'
    complete_bytes=len(driver.encoded(candidate))
    assert complete_bytes<=driver.RESULT_CAP
    print('MANUFACTURED_PACKET_FORECAST',json.dumps({'compressed_bytes':(tmp_path/'owned.npz').stat().st_size,
        'expanded_bytes':expanded,'NPY_members':929,'solves':len(record['segments']),'jumps':len(receipts),
        'records':sum(row['state_shape'][1] for row in record['segments']),
        'maximum_receipt_bytes':max(len(driver.encoded(row)) for row in receipts.values()),
        'manufactured_complete_publication_bytes':complete_bytes},sort_keys=True))
    for row in candidate['segments']:row['solver']['message']='\0'*256
    oversized=driver.encoded(candidate);reduced=json.loads(driver.bounded_result(candidate))
    assert reduced['passed'] is False and reduced['failure']['code']=='RESULT_CAP'
    assert reduced['complete_candidate_bytes']==len(oversized)
    assert reduced['complete_candidate_sha256']==hashlib.sha256(oversized).hexdigest()
    payload=driver.bounded_result({'schema':'synthetic','passed':False,'failure':{'code':'FIRST'},
        'segments':['x'*100000], 'jumps':[]})
    report=json.loads(payload)
    assert report['passed'] is False and report['failure']['code']=='RESULT_CAP'
    assert report['prior_failure']=={'code':'FIRST'}


def test_metabolic_precision_pool_and_bit_carry_falsifiers_are_separate_from_source_precision(tmp_path):
    args,kwargs,_,_=execute_fixture(tmp_path)
    trajectories,initial,parameters,receipts,adapter=driver.execute(*args,**kwargs)
    with np.load(tmp_path/'owned.npz',allow_pickle=False) as raw: original={n:raw[n].copy() for n in raw.files}
    def assess(changes):
        arrays={n:v.copy() for n,v in original.items()}
        changes(arrays); path=tmp_path/'manufactured_changed.npz';np.savez(path,**arrays)
        return driver.assess(np,adapter,trajectories,initial,parameters,path,receipts)
    result=assess(lambda a:a['coarse_no_EGF_begin_i2_rates'].__setitem__((0,3),1.))
    assert result['passed'] is False and result['maximum_scaled_errors']['rates']>1
    def pool_change(arrays):
        for accuracy in ('coarse','fine'):arrays[accuracy+'_no_EGF_begin_i2_states'][adapter.STATE_NAMES.index('NTP'),3]+=.25
    result=assess(pool_change)
    assert result['passed'] is False and result['maximum_scaled_errors']['cofactor_pools']>1
    with pytest.raises(ValueError,match='CARRY'):
        assess(lambda a:a['coarse_no_EGF_begin_i0_jump_before'].__setitem__(0,1.+1e-12))
    # Different source standard/tight histories are deliberately not treated as
    # an extra metabolic convergence pair or equalized by a hidden dose factor.
    result=driver.assess(np,adapter,trajectories,initial,parameters,tmp_path/'owned.npz',receipts)
    assert result['passed'] is True
    endpoint=result['ATP_final_minus_matched_zero_M']
    assert endpoint['fine_no_EGF_begin']!=endpoint['fine_no_EGF_tight_begin']


def test_widest_binary64_stock_receipts_remain_bounded_and_zero_rounding_explicit():
    recipe=driver.compile_recipe(*recipe_fixture(),context='Human2_Ham');Pool,transact=driver.transaction_functions()
    names=(*fake_core().STATE_NAMES,'PPi_accounting'); widths=[]
    for number in (float.fromhex('0x0.0000000000001p-1022'),float.fromhex('0x1.fffffffffffffp+1023')):
        before=[number]*27+[0.]
        after,receipt=driver.prepare_jump(recipe,requested=Fraction(),volume=driver.TARGET_VOLUME,state_order=names,
            concentrations=before,Pool=Pool,transact=transact,context={})
        assert all(struct.pack('<d',a)==struct.pack('<d',b) for a,b in zip(before,after))
        assert receipt['jump']['rounding_error']==['0']*28
        widths.append(len(driver.encoded(receipt)))
    print('MANUFACTURED_RECEIPT_WIDTHS',widths)
    assert max(widths)<=driver.RAW_BOUNDS['receipt_bytes']


def test_owned_late_alarm_handler_cannot_leave_a_true_verdict():
    tree=ast.parse((ROOT/driver.SELF).read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    handler=next(n for n in function.body if isinstance(n,ast.Try)).handlers[0]
    def apply(statements):
        namespace={'record':{'passed':True,'failure':None},'error':TimeoutError('synthetic late alarm'),
            'failure_record':driver.failure_record}
        exec(compile(ast.fix_missing_locations(ast.Module(body=statements,type_ignores=[])),'<owned-handler-fixture>','exec'),namespace)
        return namespace['record']
    # The reverse one-line witness demonstrates the genuine failure condition;
    # no protected runtime/source/default function is called by this fixture.
    old=[n for n in handler.body if not (isinstance(n,ast.Assign) and any(
        isinstance(t,ast.Subscript) and isinstance(t.slice,ast.Constant) and t.slice.value=='passed' for t in n.targets))]
    assert apply(old)['passed'] is True
    assert apply(handler.body)['passed'] is False and apply(handler.body)['failure'] is not None


def test_manufactured_profile_freeze_forecast_and_metadata_auth_never_reads_source_raw(monkeypatch):
    monkeypatch.setattr(driver,'contracts',lambda:{'manufactured':True})
    draft={**driver.profile_contract(),'status':'DRAFT','registered_UTC':'2000-01-01T00:00:00Z',
        'approval_sha256':{},'input_sha256':{name:driver.FIXED_PINS.get(name,'a'*64) for name in driver.INPUTS}}
    driver.require_plan(draft,frozen=False)
    frozen={**draft,'status':'FROZEN','approval_sha256':{driver.ROOT_REVIEW:'b'*64,driver.PEER_REVIEW:'c'*64}}
    driver.require_plan(frozen)
    forecast=2*len(driver.encoded(draft))+320+2*1536
    assert forecast<=24576 and driver.SOURCE_RAW not in driver.INPUTS
    calls=[];monkeypatch.setattr(driver,'public_identity',lambda name,checksum:calls.append(name))
    monkeypatch.setattr(driver,'runtime_helpers',lambda:pytest.fail('Metadata authentication called numerical/RECORD helper'))
    driver.authenticate(frozen,libraries=False)
    assert calls==list(driver.INPUTS) and driver.SOURCE_RAW not in calls
    wrong=json.loads(driver.encoded(frozen));wrong['source_request_definition']['additional_volume_or_nM_conversion']=True
    with pytest.raises(ValueError):driver.require_plan(wrong)
    print('MANUFACTURED_PROFILE_FORECAST',json.dumps({'inputs':len(driver.INPUTS),'phase_paths':len(driver.PHASE_FILES),
        'draft_bytes':len(driver.encoded(draft)),'profiles_and_receipts_bound':forecast},sort_keys=True))
