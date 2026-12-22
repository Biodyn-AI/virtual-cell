"""Manufactured-only tests for the independent PTEN impulse saved reviewer."""
from fractions import Fraction as F
import importlib.util
import io
import math
from pathlib import Path
import struct
import zipfile

import pytest


MODULE = Path(__file__).resolve().parents[1] / 'code_history/review_pten_amount_impulse_saved_v1.py'
spec = importlib.util.spec_from_file_location('independent_pten_impulse', MODULE)
reviewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reviewer)


def manufactured_sources():
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    bindings = {aa: (aa+'_free', aa+'_charged', aa+'_empty', aa) for aa in amino_acids}
    currencies = {name: ('currency_'+name, '', 0) for name in
                  ('ATP', 'AMP', 'PPi', 'GTP', 'GDP', 'Pi', 'water', 'proton')}
    contexts = []
    for context in ('REGP20', 'Human2_Ham'):
        rows = []
        for aa, (free, charged, empty, _) in bindings.items():
            rows.append({'aa': aa, 'charged_id': charged, 'empty_id': empty,
                         'producers': [{'reaction': 'synthetic_'+aa, 'native_charger': True,
                                        'direction': 'forward', 'boundary': False,
                                        'charged_coefficient_in_direction': 1,
                                        'stoichiometry': {free: -1, charged: 1, empty: -1,
                                                         'currency_ATP': -1,
                                                         'currency_AMP': 1, 'currency_PPi': 1}}]})
        contexts.append({'model': context, 'amino_acids': rows})
    return {aa: 1 for aa in amino_acids}, bindings, currencies, {'models': contexts}


def test_complete_recipe_preserves_primary_and_native_charger_cancellation():
    counts, bindings, currencies, evidence = manufactured_sources()
    recipe = reviewer.reconstruct_recipe(counts, bindings, currencies, evidence, 'synthetic_chain')
    assert recipe['length'] == 20 and recipe['gtp_per_chain'] == 38
    net = recipe['net']
    assert {k: net['currency_'+k] for k in ('ATP', 'AMP', 'PPi', 'GTP', 'GDP', 'Pi')} == {
        'ATP': -20, 'AMP': 20, 'PPi': 20, 'GTP': -38, 'GDP': 38, 'Pi': 38}
    assert net['currency_water'] == -39 and net['currency_proton'] == 58
    assert net['synthetic_chain'] == 1 and sum(net[aa+'_free'] for aa in counts) == -20
    # Forty tRNA resources, five energy/water/proton terms and the chain product.
    assert len(recipe['primary']) == 46 and len(recipe['cancelled_tRNA']) == 40
    assert all(not key.endswith(('_charged', '_empty')) for key in net)
    assert [len(rows) for rows in recipe['selected_chargers']] == [20, 20]
    evidence['models'][1]['amino_acids'][0]['producers'][0]['stoichiometry']['currency_AMP'] = 0
    with pytest.raises(ValueError, match='CHARGER'):
        reviewer.reconstruct_recipe(counts, bindings, currencies, evidence, 'synthetic_chain')


def test_one_exact_extent_includes_products_boundary_obligations_and_shortfall():
    vector = {'ATP': -2, 'AMP': 2, 'PPi': 2, 'GTP': -3, 'GDP': 3, 'Pi': 3,
              'AA': -1, 'water': -4, 'proton': 5, 'chain': 1}
    stocks = {'ATP': F(1), 'AMP': F(0), 'PPi': F(0), 'GTP': F(6), 'GDP': F(0), 'Pi': F(0)}
    owners = {key: 'explicit_synthetic_boundary' for key in ('AA', 'water', 'proton', 'chain')}
    receipt = reviewer.stock_transaction(vector, stocks, owners, F(1))
    assert receipt['max_tracked_extent'] == receipt['applied_extent'] == F(1, 2)
    assert receipt['shortfall_extent'] == F(1, 2) and receipt['limited'] is True
    assert receipt['stocks_after']['ATP'] == 0 and receipt['stocks_after']['GTP'] == F(9, 2)
    assert receipt['boundary_changes']['AA'] == -F(1, 2)
    assert receipt['boundary_obligations_proven'] is False
    assert all(receipt['stock_changes'][k] == vector[k]*F(1, 2) for k in stocks)
    with pytest.raises(ValueError, match='OWNERSHIP'):
        reviewer.stock_transaction(vector, stocks, {}, F(1))
    with pytest.raises(ValueError):
        reviewer.stock_transaction(vector, stocks, owners, True)
    zero = reviewer.stock_transaction(vector, stocks, owners, F(0))
    assert zero['shortfall_extent'] == 0 and zero['stocks_after'] == stocks


def test_jump_rounding_volume_clock_and_extended_phosphorus():
    before = {'ATP': 0.01, 'AMP': 0.002, 'PPi': 0.0, 'GTP': 0.003, 'GDP': 0.004, 'Pi': 0.005,
              'unmodified': -0.0}
    vector = {'ATP': -2, 'AMP': 2, 'PPi': 2, 'GTP': -3, 'GDP': 3, 'Pi': 3}
    extent = F(1, 10**18)
    volume = F.from_float(1e-12)
    changes = {key: coefficient*extent for key, coefficient in vector.items()}
    after = {key: float(F.from_float(value)+changes.get(key, F())/volume)
             if key in changes else value for key, value in before.items()}
    proof = reviewer.verify_jump(before, after, changes, volume)
    assert proof['all_binary64_targets_equal'] is True
    assert reviewer.phosphorus_change(vector, {'ATP': 3, 'AMP': 1, 'PPi': 2,
                                              'GTP': 3, 'GDP': 2, 'Pi': 1}) == 0
    assert reviewer.source_request(F(1, 10**18), 60) == F(60, 10**18)
    assert reviewer.source_request(F(1, 10**18), F(1)) != F(60, 10**18)
    wrong = dict(after); wrong['AMP'] = before['AMP']
    with pytest.raises(ValueError, match='JUMP'):
        reviewer.verify_jump(before, wrong, changes, volume)
    wrong = dict(after); wrong['unmodified'] = 0.0
    with pytest.raises(ValueError, match='UNCHANGED'):
        reviewer.verify_jump(before, wrong, changes, volume)
    same_delta = {key: 2*value for key, value in changes.items()}
    assert reviewer.verify_jump(before, after, same_delta, 2*volume)['all_binary64_targets_equal']
    # The source publishes every coordinate's change, including explicit zero.
    all_changes = {key: changes.get(key, F()) for key in before}
    zero_proof = reviewer.verify_jump(before, after, all_changes, volume)
    assert reviewer.parse_ratio(zero_proof['amount_rounding_error']['unmodified']) == 0


def npy(shape, values, dtype='<f8', fortran=False):
    header = repr({'descr': dtype, 'fortran_order': fortran, 'shape': shape})
    padding = (-(10+len(header)+1)) % 64
    raw_header = (header+' '*padding+'\n').encode('ascii')
    body = bytes(values) if dtype == '|u1' else struct.pack('<'+'d'*len(values), *values)
    return b'\x93NUMPY\x01\x00'+len(raw_header).to_bytes(2, 'little')+raw_header+body


def zip_arrays(members):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members:
            archive.writestr(name+'.npy', payload)
    return stream.getvalue()


def test_owned_npz_namespace_shapes_receipt_dtype_and_complete_crc():
    payload = zip_arrays([('initial', npy((28,), [0.]*28)),
                          ('coarse_on_states', npy((28, 2), [1.]*56, fortran=True)),
                          ('coarse_impulse_receipt_json', npy((3,), b'{}\n', '|u1'))])
    arrays = reviewer.read_owned_npz(payload)
    assert arrays['coarse_on_states']['shape'] == (28, 2)
    assert arrays['coarse_on_states']['fortran'] is True
    assert reviewer.receipt_json(arrays['coarse_impulse_receipt_json']) == {}
    for bad in [zip_arrays([('ancestor_raw', npy((1,), [0.]))]),
                zip_arrays([('initial', npy((41,), [0.]*41))]),
                zip_arrays([('coarse_impulse_receipt_json', npy((1,), [0.]))]),
                zip_arrays([('coarse_impulse_receipt_json', npy((14,), b'{"a":0,"a":1}\n', '|u1'))])]:
        with pytest.raises(ValueError):
            parsed = reviewer.read_owned_npz(bad)
            if 'coarse_impulse_receipt_json' in parsed:
                reviewer.receipt_json(parsed['coarse_impulse_receipt_json'])
    duplicate = zip_arrays([('initial', npy((28,), [0.]*28)), ('initial', npy((28,), [0.]*28))])
    with pytest.raises(ValueError, match='NPZ'):
        reviewer.read_owned_npz(duplicate)
    maximum_receipt=b'{"pad":"'+b'x'*(65536-len(b'{"pad":""}\n'))+b'"}\n'
    parsed=reviewer.read_owned_npz(zip_arrays([
        ('fine_impulse_receipt_json',npy((65536,),maximum_receipt,'|u1'))]))
    assert len(reviewer.receipt_json(parsed['fine_impulse_receipt_json'])['pad'])==65525
    too_large=b'{"pad":"'+b'x'*65526+b'"}\n'
    with pytest.raises(ValueError):
        reviewer.read_owned_npz(zip_arrays([
            ('fine_impulse_receipt_json',npy((len(too_large),),too_large,'|u1'))]))


def manufactured_trajectories():
    names = ('Glucose_media', 'Glucose', 'G6P', 'F6P', 'F16BP', 'GAP', 'DHAP', 'BPG',
             'ThreePG', 'TwoPG', 'PEP', 'Pyruvate', 'Lactate', 'Lactate_media', 'ATP',
             'ADP', 'AMP', 'Phosphate', 'NTP', 'NDP', 'Phosphocreatine', 'Creatine',
             'NAD', 'NADH', 'F26BP', 'Citrate', 'Phenylalanine')
    state = {name: 1. for name in names}
    initial = list(state.values())+[0.]
    on = initial.copy();on[names.index('ATP')] -= 1e-7;on[names.index('AMP')] += 1e-7;on[-1] += 1e-7
    model = {'state_names': names, 'rate_names': tuple('r'+str(i) for i in range(17)),
             'initial': state, 'parameters': {}, 'stoichiometry': [[0]*17 for _ in names]}
    arrays = {'initial': reviewer.read_npy(npy((28,), initial))};segments=[];origins={}
    for accuracy in ('coarse', 'fine'):
        origins[accuracy] = dict(zip(names+('PPi_accounting',), on))
        arrays[accuracy+'_impulse_initial'] = reviewer.read_npy(npy((28,), on))
        arrays[accuracy+'_impulse_receipt_json'] = reviewer.read_npy(npy((3,), b'{}\n', '|u1'), True)
        for phase in ('baseline', 'off', 'on'):
            label=accuracy+'_'+phase;n=20 if phase=='baseline' else 40
            times=[0.]+[10**(-5+7*i/(n-2)) for i in range(n-1)]
            values=on if phase=='on' else initial
            arrays[label+'_times']=reviewer.read_npy(npy((n,),times))
            arrays[label+'_states']=reviewer.read_npy(npy((28,n),[value for value in values for _ in times]))
            arrays[label+'_rates']=reviewer.read_npy(npy((17,n),[0.]*(17*n)))
            segments.append({'label':label,'solver_returned':True,'state_shape':[28,n],
                             'rate_columns':n,'solver':{'success':True,'message':'synthetic',
                                                      'nfev':1,'njev':0,'nlu':0}})
    return arrays,segments,model,origins


def test_complete_200_record_replay_clone_and_ppi_sidecar_falsifiers():
    arrays,segments,model,origins=manufactured_trajectories()
    evaluate=lambda state:{name:0. for name in model['rate_names']}
    audited=reviewer.audit_trajectories(arrays,segments,model,origins,evaluate)
    assert audited['complete'] is True and audited['returned_records']==200
    assert audited['rate_columns_replayed']==200
    assert audited['maximum_scaled_errors']['formal_phosphate'] < 1
    assert audited['maximum_scaled_errors']['states']==audited['maximum_scaled_errors']['rates']==0
    changed=dict(arrays);bad=dict(arrays['fine_on_states'])
    values=[reviewer.array_value(bad,i,j) for i in range(28) for j in range(40)]
    values[-1]=0.
    changed['fine_on_states']=reviewer.read_npy(npy((28,40),values))
    with pytest.raises(ValueError,match='PPI'):
        reviewer.audit_trajectories(changed,segments,model,origins,evaluate)
    changed=dict(arrays);bad=dict(arrays['fine_off_states'])
    values=[reviewer.array_value(bad,i,j) for i in range(28) for j in range(40)];values[0]=2.
    changed['fine_off_states']=reviewer.read_npy(npy((28,40),values))
    with pytest.raises(ValueError,match='CARRYOVER'):
        reviewer.audit_trajectories(changed,segments,model,origins,evaluate)
    with pytest.raises(ValueError,match='RATE_BITS'):
        reviewer.audit_trajectories(arrays,segments,model,origins,
                                    lambda state:{name:1. for name in model['rate_names']})


def test_full_receipt_reconstruction_rejects_chemical_and_rounding_changes():
    counts,bindings,currencies,evidence=manufactured_sources()
    _,_,model,_=manufactured_trajectories()
    names=model['state_names']+('PPi_accounting',)
    before={**model['initial'],'PPi_accounting':0.}
    reference={'event':'PTEN_protein','reference':'synthetic_accession','length':20,
               'sequence_sha256':'a'*64,'kind':'protein','counts':counts}
    after,receipt=reviewer.expected_impulse(reference,bindings,currencies,evidence,names,before,
                                           q0=1e-18,volume=1e-12)
    verified=reviewer.verify_impulse(receipt,reference,bindings,currencies,evidence,names,before,
                                    q0=1e-18,volume=1e-12)
    assert verified==after and receipt['transaction']['shortfall_extent']=='0'
    assert receipt['transaction']['boundary_obligations_proven'] is False
    assert receipt['recipe']['gross_tRNA_availability_proven'] is False
    assert receipt['transaction']['full_requested_pulse_applied'] is True
    assert {row['state'] for row in receipt['transaction']['stocks']} == {
        'ATP','AMP','PPi_accounting','NTP','NDP','Phosphate'}
    assert not any(row['state'].endswith('_media') for row in receipt['transaction']['stocks'])
    assert receipt['jump']['state_order']==list(names)
    poor=dict(before);poor['ATP']=1e-7
    _,limited=reviewer.expected_impulse(reference,bindings,currencies,evidence,names,poor,
                                       q0=1e-18,volume=1e-12)
    assert limited['transaction']['full_requested_pulse_applied'] is False
    assert limited['transaction']['compatibility_status']=='availability_limited_tracked_stocks'
    assert [row['state'] for row in limited['transaction']['limiting_tracked_pools']]==['ATP']
    assert limited['transaction']['physical_synthesis_completion_proven'] is False
    import copy
    bad=copy.deepcopy(receipt);bad['transaction']['stocks'][0]['change']='1'
    with pytest.raises(ValueError,match='COMPLETE_IMPULSE_RECEIPT'):
        reviewer.verify_impulse(bad,reference,bindings,currencies,evidence,names,before,
                                q0=1e-18,volume=1e-12)
    bad=copy.deepcopy(receipt);bad['jump']['rounding_error'][0]='1/2'
    with pytest.raises(ValueError,match='COMPLETE_IMPULSE_RECEIPT'):
        reviewer.verify_impulse(bad,reference,bindings,currencies,evidence,names,before,
                                q0=1e-18,volume=1e-12)


def test_truthful_shortfall_and_failed_source_never_promoted():
    source={'passed':True,'failure':None,'all_input_pins_unchanged_after':True,
            'assessment':{'passed':True},'full_requested_pulse_applied':False}
    audit={'complete':True,'numerical_criteria_passed':True}
    receipts={a:{'transaction':{'full_requested_pulse_applied':False}} for a in ('coarse','fine')}
    assert reviewer.validate_verdict(source,audit,receipts) is True
    for mutation in ({'failure':{'code':'late'}},{'all_input_pins_unchanged_after':False},
                     {'assessment':{'passed':False}},{'full_requested_pulse_applied':True}):
        with pytest.raises(ValueError):
            reviewer.validate_verdict(dict(source,**mutation),audit,receipts)
    failed=dict(source,passed=False,failure={'code':'late'})
    assert reviewer.validate_verdict(failed,audit,receipts) is False
    with pytest.raises(ValueError):
        reviewer.validate_verdict(dict(failed,failure=None),audit,receipts)
