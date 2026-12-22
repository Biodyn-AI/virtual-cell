"""Manufactured-only engine-free native dense-source replay tests."""
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import zlib
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'independent_native_dense_source', ROOT/'code_history/review_native_dusp6_dense_source_saved_v1.py')
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)

CASES = ('no_EGF', 'no_EGF_tight', 'EGF_1nM', 'EGF_1nM_tight')


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode()


def header(case=CASES[0]):
    return {'schema': 'native_dusp6_dense_stream_v1', 'case': case,
            'protocol_sha256': '1'*64, 'metadata_contract_sha256': '2'*64,
            'coordinates': ['m_DUSP6', 'EIF4E'], 'coordinate_scales': [2., 4.],
            'amount_basis': 'retained_native_amount_coordinates', 'concentration_unit': 'nM',
            'clock_unit': 'source_second', 'provenance': 'native_dusp6_dense_source_v1/'+case,
            'record_format': '<ddB3x5d5d12dI', 'record_bytes': 200,
            't_start': 0., 't_stop': 86400.}


def packed_record(left=0., right=86400., order=1, *, D=None):
    if D is None:
        D = ((2., 4.),) + ((0., 0.),)*order
    shifts = [right-float(index) for index in range(order)] + [0.]*(5-order)
    denominators = [float(index+1) for index in range(order)] + [0.]*(5-order)
    differences = [value for row in D for value in row] + [0.]*(2*(5-order))
    first = struct.pack('<ddB3x5d5d12d', left, right, order,
                        *shifts, *denominators, *differences)
    assert len(first) == 196
    return first+struct.pack('<I', zlib.crc32(first))


def stream(case=CASES[0], records=None):
    body = encoded(header(case))
    return b'VHCDBF1\n'+struct.pack('<I', len(body))+body+(packed_record() if records is None else records)


def changed_crc(record, start, replacement):
    first = record[:start]+replacement+record[start+len(replacement):196]
    return first+struct.pack('<I', zlib.crc32(first))


def test_stream_header_exact_layout_crc_padding_and_actual_retained_basis():
    payload = stream()
    parsed = review.parse_stream(payload, header(), source_passed=True)
    assert parsed['complete'] and len(parsed['records']) == 1
    item = parsed['records'][0]
    assert item['D'].shape == (2, 2)
    assert item['t_shift'].tolist() == [86400.] and item['denom'].tolist() == [1.]
    assert parsed['record_bytes'] == 200 and parsed['tail_bytes'] == 0
    # CRC validation alone cannot make noncanonical unused bytes admissible.
    for corrupted in (changed_crc(packed_record(), 17, b'\x01'),
                      changed_crc(packed_record(), 28, struct.pack('<d', -0.)),
                      changed_crc(packed_record(), 68, struct.pack('<d', -0.)),
                      changed_crc(packed_record(), 132, struct.pack('<d', -0.))):
        with pytest.raises(ValueError): review.parse_stream(stream(records=corrupted), header(), source_passed=True)
    corrupt = bytearray(packed_record()); corrupt[30] ^= 1
    with pytest.raises(ValueError, match='CRC'):
        review.parse_stream(stream(records=bytes(corrupt)), header(), source_passed=True)
    five = packed_record(order=5, D=((2., 4.),)*6)
    assert review.parse_stream(stream(records=five), header(), source_passed=True)['records'][0]['order'] == 5


def test_complete_namespace_shared_step_cap_and_opaque_failure_tail_are_separate():
    all_streams = {case:stream(case) for case in CASES}
    all_headers = {case:header(case) for case in CASES}
    audit = review.parse_stream_bundle(all_streams, all_headers, source_passed=True)
    assert audit['accepted_steps'] == 4 and audit['complete']
    with pytest.raises(ValueError):
        review.parse_stream_bundle({**all_streams, 'unexpected': b''}, all_headers, source_passed=True)
    with pytest.raises(ValueError):
        review.parse_stream_bundle({CASES[0]: all_streams[CASES[0]]}, all_headers, source_passed=True)
    # Failure retains exact opaque bytes beyond its last complete authenticated record.
    tail = b'\x01\x02retained-short-write'
    parsed = review.parse_stream(stream(records=packed_record()+tail), header(), source_passed=False)
    assert not parsed['complete'] and parsed['tail_bytes'] == len(tail)
    assert parsed['tail_sha256'] == hashlib.sha256(tail).hexdigest()
    assert len(parsed['records']) == 1
    with pytest.raises(ValueError):
        review.parse_stream(stream(records=packed_record()+tail), header(), source_passed=True)
    tiny = {case:stream(case, b'') for case in CASES}
    many = b''.join(packed_record(float(i), float(i+1)) for i in range(10001))
    tiny[CASES[0]] = stream(CASES[0], many)
    with pytest.raises(ValueError, match='STEP_CAP'):
        review.parse_stream_bundle(tiny, all_headers, source_passed=False)


def test_header_identity_and_knot_adjacency_cannot_be_repaired_or_extrapolated():
    with pytest.raises(ValueError): review.parse_stream(stream(), header(CASES[1]), source_passed=True)
    with pytest.raises(ValueError): review.parse_stream(b'wrong!!!'+stream()[8:], header(), source_passed=True)
    over = b'VHCDBF1\n'+struct.pack('<I', 1024)+b' '*1024
    with pytest.raises(ValueError): review.parse_stream(over, header(), source_passed=False)
    gap = packed_record(0., 10.)+packed_record(11., 86400.)
    with pytest.raises(ValueError, match='ADJACENCY'):
        review.parse_stream(stream(records=gap), header(), source_passed=True)
    for bad in (packed_record(0., 0.), packed_record(order=0, D=((1., 1.),)),
                packed_record(D=((float('nan'), 1.), (0., 0.)))):
        with pytest.raises(ValueError): review.parse_stream(stream(records=bad), header(), source_passed=True)


def test_independent_gauss_rules_reproduce_polynomials_and_compare_counter_differences():
    for order in (16, 32):
        nodes, weights = review.gauss_rule(order)
        assert len(nodes) == order and all(weight > 0 for weight in weights)
        assert abs(sum(weights)-2.) < 2e-14
        assert tuple(nodes) == tuple(sorted(nodes))
        for degree in (0, 1, 2, 5, 13):
            actual = review.gauss_integral(lambda x:x**degree, -1., 1., order)
            expected = 0. if degree % 2 else 2./(degree+1)
            assert abs(actual-expected) < 2e-14
    knots = [float(i) for i in range(10)]
    sums16 = [review.gauss_integral(lambda _:2e-12, a, b, 16) for a,b in zip(knots, knots[1:])]
    sums32 = [review.gauss_integral(lambda _:2e-12, a, b, 32) for a,b in zip(knots, knots[1:])]
    counters = [2e-12*time for time in knots]
    audit = review.integral_comparison(sums16, sums32, [2e-12]*9, counters,
                                       absolute_scale=1e-26, relative_scale=1e-5, counter_floor=-1e-28)
    assert audit['passed'] and audit['intervals'] == 9
    changed = list(counters); changed[-1] += 1e-12
    assert not review.integral_comparison(sums16, sums32, [2e-12]*9, changed,
                                          absolute_scale=1e-26, relative_scale=1e-5, counter_floor=-1e-28)['passed']
    near_zero = [0.]*9+[-5e-29]
    audit = review.integral_comparison([0.]*9,[0.]*9,[0.]*9,near_zero,
                                       absolute_scale=1e-26,relative_scale=1e-5,counter_floor=-1e-28)
    assert audit['passed'] and audit['negative_counter_increments'] == 1
    assert audit['minimum_counter_mol'] == -5e-29 and audit['minimum_counter_increment_mol'] == -5e-29
    assert audit['counter_increments_used_as_requests'] is False
    with pytest.raises(ValueError):
        review.integral_comparison([0.]*9,[0.]*9,[0.]*9,[0.]*9+[-2e-28],
                                    absolute_scale=1e-26,relative_scale=1e-5,counter_floor=-1e-28)
    with pytest.raises(ValueError):
        review.integral_comparison([-5e-29]*9,[0.]*9,[0.]*9,[0.]*10,
                                    absolute_scale=1e-26,relative_scale=1e-5,counter_floor=-1e-28)
    with pytest.raises(ValueError): review.gauss_integral(lambda _:float('nan'), 0., 1., 16)
    with pytest.raises(ValueError): review.gauss_integral(lambda _:1., 1., 0., 16)


def test_v5_full_counters_convert_once_while_native_columns_and_compact_mol_are_unchanged():
    original = np.arange(10*1202, dtype='<f8').reshape(10, 1202)/100.
    before = original.tobytes()
    converted = review.legacy_full_reference(original, 2.)
    assert converted.shape == (10, 1202) and original.tobytes() == before
    assert converted[:,:1196].tobytes() == original[:,:1196].tobytes()
    expected = original[:,1196:]*2.*1e-9
    assert converted[:,1196:].tobytes() == expected.tobytes()
    new = np.empty((10,1204), dtype='<f8'); new[:,:1202] = original
    new[:,1202:] = 123.  # These new TC counters have no invented V5 reference.
    quantities = np.ones((10,922), dtype='<f8')
    quantities[:,-8:-2] = expected; quantities[:,-2:] = 123.
    comparison = review.checkpoint_reference_comparison(new, quantities, original, 2.,
                                                        native_scale=(1e-6,.005), counter_scale=(1e-26,1e-5))
    assert comparison['passed'] and comparison['coordinates_compared'] == 1202
    assert comparison['new_counters_without_V5_reference'] == 2
    new[-1,1195] += 1.
    assert not review.checkpoint_reference_comparison(new, quantities, original, 2.,
                                                     native_scale=(1e-6,.005), counter_scale=(1e-26,1e-5))['passed']
    new[-1,1195] = original[-1,1195]
    wrongly_scaled = quantities.copy(); wrongly_scaled[:,-8:-2] *= 2.*1e-9
    assert not review.checkpoint_reference_comparison(new, wrongly_scaled, original, 2.,
                                                     native_scale=(1e-6,.005), counter_scale=(1e-26,1e-5))['passed']


def test_all_identical_input_qprime_coordinates_are_checked_without_full_derivative_claim():
    direct = np.arange(11*922, dtype='<f8').reshape(11,922)*1e-12
    reduced = direct.copy()
    audit = review.point_witness_comparison(direct, reduced)
    assert audit['passed'] and audit['points'] == 11 and audit['coordinates'] == 922
    assert audit['full_1204_derivative_claimed'] is False
    reduced[-1,-1] += 1e-10
    assert not review.point_witness_comparison(direct, reduced)['passed']
    signed = direct.copy(); signed[0,0] = -0.
    assert not review.point_witness_comparison(direct, signed)['passed']
    with pytest.raises(ValueError):
        review.point_witness_comparison(direct[:10], reduced[:10])


def npy(value):
    destination = io.BytesIO()
    np.save(destination, value, allow_pickle=False)
    return destination.getvalue()


def checkpoint_arrays():
    arrays = {}
    for case in CASES:
        for suffix in ('constructor_C0', 'coordinate_scales', 'solver_Q0', 'entry_C0'):
            arrays[case+'_'+suffix] = np.ones(1204,dtype='<f8')
        arrays[case+'_times'] = np.arange(10,dtype='<f8')
        arrays[case+'_solver_coordinates'] = np.ones((10,922),dtype='<f8')
        arrays[case+'_full_concentrations'] = np.ones((10,1204),dtype='<f8')
        for suffix in ('point_birth_rates','literal_birth_rates'):
            arrays[case+'_'+suffix] = np.zeros((11,8),dtype='<f8')
        for suffix in ('point_direct_qprime','point_reduced_qprime'):
            arrays[case+'_'+suffix] = np.zeros((11,922),dtype='<f8')
        for suffix in ('quadrature_amounts','quadrature_errors'):
            arrays[case+'_'+suffix] = np.zeros(9,dtype='<f8')
        arrays[case+'_quadrature_evaluations'] = np.ones(9,dtype='<u8')
        arrays[case+'_last_solver_time'] = np.array([86400.],dtype='<f8')
        arrays[case+'_last_solver_coordinates'] = np.ones(922,dtype='<f8')
    return arrays


def archive(entries):
    destination = io.BytesIO()
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as package:
        for name,payload in entries:
            package.writestr(name+'.npy',payload)
    return destination.getvalue()


def test_strict_npy_and_all64_header_barrier_precede_any_array_decoder_call():
    arrays = checkpoint_arrays()
    assert len(arrays) == 64 and set(arrays) == set(review.checkpoint_shapes())
    payload = archive([(name,npy(value)) for name,value in arrays.items()])
    decoded = review.read_checkpoints(payload, source_passed=True)
    assert set(decoded) == set(arrays)
    for name,value in arrays.items():
        assert decoded[name].dtype == value.dtype and decoded[name].tobytes() == value.tobytes()
    calls = []
    def spy(payload,offset,dtype,shape):
        calls.append(shape)
        return np.frombuffer(payload,dtype=dtype,offset=offset).reshape(shape)
    entries = [(name,npy(value)) for name,value in arrays.items()]
    last_name,last_value = entries[-1]
    entries[-1] = (last_name,npy(np.array([True],dtype='?')))
    with pytest.raises(ValueError):
        review.read_checkpoints(archive(entries),source_passed=True,array_decoder=spy)
    assert calls == []
    for bad in (npy(np.zeros((10,922),dtype='f4')),
                npy(np.asfortranarray(np.ones((10,922),dtype='<f8'))),
                npy(np.ones(1,dtype='<f8')).replace(b"'<f8'", b"'|O8'"), b'not-npy'):
        with pytest.raises(ValueError): review.npy_header(bad,(10,922),'<f8')
    malformed = b"{'descr':'<f8','fortran_order':False,'shape':(1,)}"
    bad = b'\x93NUMPY\x01\x00'+struct.pack('<H',len(malformed))+malformed+struct.pack('<d',1.)
    with pytest.raises(ValueError): review.npy_header(bad,(1,),'<f8')


    legacy=np.arange(6,dtype='<f8').reshape(3,2).T
    payload=npy(legacy)
    with pytest.raises(ValueError):review.npy_header(payload,(2,3),'<f8')
    head=review.npy_header(payload,(2,3),'<f8',allow_fortran=True)
    assert head['fortran_order'] is True
    decoded=np.frombuffer(payload,dtype='<f8',offset=head['offset']).reshape((2,3),order='F')
    assert np.array_equal(decoded,legacy)


def test_new_checkpoint_namespace_is_complete_or_a_bounded_explicit_failed_prefix():
    arrays = checkpoint_arrays(); entries = [(name,npy(value)) for name,value in arrays.items()]
    for damaged in (entries[:-1], entries+[entries[0]], entries+[('unregistered',npy(np.ones(1)))]):
        with pytest.raises(ValueError): review.read_checkpoints(archive(damaged),source_passed=True)
    prefix = {name:value for name,value in arrays.items() if name.startswith(CASES[0]+'_')}
    for suffix in ('times','solver_coordinates','full_concentrations'):
        prefix[CASES[0]+'_'+suffix] = prefix[CASES[0]+'_'+suffix][:3]
    for suffix in ('point_birth_rates','literal_birth_rates','point_direct_qprime','point_reduced_qprime'):
        prefix[CASES[0]+'_'+suffix] = prefix[CASES[0]+'_'+suffix][:4]
    for suffix in ('quadrature_amounts','quadrature_errors','quadrature_evaluations'):
        prefix[CASES[0]+'_'+suffix] = prefix[CASES[0]+'_'+suffix][:2]
    raw = archive([(name,npy(value)) for name,value in prefix.items()])
    assert review.read_checkpoints(raw,source_passed=False)[CASES[0]+'_solver_coordinates'].shape == (3,922)
    with pytest.raises(ValueError): review.read_checkpoints(raw,source_passed=True)
    corrupted = bytearray(raw); corrupted[-1] ^= 1
    with pytest.raises(ValueError): review.read_checkpoints(bytes(corrupted),source_passed=False)
    with pytest.raises(ValueError,match='NPZ_EXPANDED_BOUND'):
        review.read_checkpoints(archive([(name,b'x'*131072) for name in list(arrays)[:17]]),
                                source_passed=False)


def synthetic_layout():
    species = [name for index in range(141) for name in ('ag_G'+str(index),'ig_G'+str(index))]
    species += ['m_DUSP6','EIF4E']+['native_'+str(index) for index in range(912)]
    species += ['counter_'+str(index) for index in range(8)]
    rows = [[index+1,'G'+str(index),'C',0,'on_'+str(index),'off_'+str(index),0]
            for index in range(141)]
    parameters = {name:value for row in rows for name,value in ((row[4],1.),(row[5],3.))}
    scales = np.full(1204,2e-9,dtype='<f8')
    original = np.ones(1204,dtype='<f8'); original[:282:2] = .25; original[1:282:2] = .75
    original[-8:] = 0.
    Q0 = original*scales; entry = Q0/scales
    kept = list(range(282,1204))
    return species,rows,parameters,{'C':2.},original,scales,Q0,entry,kept


def test_actual_entry_bits_and_all1204_reconstruction_keep_native_division_and_promoter_clock():
    species,rows,parameters,volumes,C0,scales,Q0,entry,kept = synthetic_layout()
    review.verify_entry_vectors(C0,scales,Q0,entry)
    changed = entry.copy(); changed[-1] = -0.
    with pytest.raises(ValueError): review.verify_entry_vectors(C0,scales,Q0,changed)
    times = np.arange(10,dtype='<f8')
    quantities = np.tile(Q0[kept],(10,1)); quantities[:,-8:] = times[:,None]*1e-12
    full = review.reconstruct_full_concentrations(times,quantities,entry,scales,species,
                                                  kept,rows,parameters,volumes)
    assert full.shape == (10,1204)
    assert full[:,kept].tobytes() == (quantities/scales[kept]).tobytes()
    assert np.all(full[:,:282:2] == .25) and np.all(full[:,1:282:2] == .75)
    audit = review.full_reconstruction_comparison(full,full.copy(),kept,
                                                 promoter_scale=(1e-6,.005))
    assert audit['passed'] and audit['retained_bit_mismatches'] == 0
    altered = full.copy(); altered[1,kept[0]] = np.nextafter(altered[1,kept[0]],np.inf)
    assert not review.full_reconstruction_comparison(full,altered,kept,
                                                      promoter_scale=(1e-6,.005))['passed']
    altered = full.copy(); altered[1,0] += 1.
    assert not review.full_reconstruction_comparison(full,altered,kept,
                                                      promoter_scale=(1e-6,.005))['passed']
    # Nonstationary witnesses catch an omitted source 1/V in the promoter clock.
    initial = entry.copy(); initial[0:2] = .5
    one = review.reconstruct_full_concentrations(np.array([0.,.5]), quantities[:2],initial,
                                                 scales,species,kept,rows,parameters,volumes)
    assert one[0,0] == .5 and abs(one[1,0]-(.25+.25*math.exp(-1.))) < 1e-14
    bad_keep = list(kept); bad_keep[-1] = bad_keep[-2]
    with pytest.raises(ValueError):
        review.reconstruct_full_concentrations(times,quantities,entry,scales,species,
                                                bad_keep,rows,parameters,volumes)


def test_all_eight_literal_trees_preserve_parentheses_units_and_closed_name_resolution():
    species = ['m_DUSP6','EIF4E']+['state_'+str(index) for index in range(1202)]
    full = np.ones((11,1204),dtype='<f8'); full[:,:2] = .1
    saturation = ['/', ['name','EIF4E'], ['+', ['name','K'], ['name','EIF4E']]]
    tree = ['*', ['name','k'], ['name','m_DUSP6'], saturation, ['name','V']]
    expressions = [tree for _ in range(8)]
    expected = .1*.1*(.1/(.2+.1))*.7*1e-9
    rates = review.literal_birth_rates(full,species,expressions,{'k':.1,'K':.2,'V':.7})
    assert rates.shape == (11,8) and all(float(value).hex() == expected.hex() for value in rates.flat)
    assert review.literal_rate_comparison(rates,rates.copy(),absolute_scale=1e-40,
                                          relative_scale=1e-12)['passed']
    altered = rates.copy(); altered[-1,-1] *= 2.
    assert not review.literal_rate_comparison(rates,altered,absolute_scale=1e-40,
                                              relative_scale=1e-12)['passed']
    for invalid in (['name','missing'], ['/', ['number',1.], ['number',0.]],
                    ['call','arbitrary'], ['number',True]):
        with pytest.raises(ValueError): review.literal_birth_rates(full,species,[invalid]*8,{})


def manufactured_complete_evidence():
    species,rows,parameters,volumes,C0,scales,Q0,entry,kept = synthetic_layout()
    times = np.array([0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.])
    Q = np.tile(Q0[kept],(10,1))
    full = review.reconstruct_full_concentrations(times,Q,entry,scales,species,kept,rows,parameters,volumes)
    metadata = {'schema':'native_dusp6_dense_source_metadata_v1','protocol_sha256':'1'*64,
        'metadata_contract_sha256':'2'*64,'species':species,'kept_indices':kept,
        'promoter_indices':list(range(282)),'promoter_parameters':parameters,'promoter_volumes':volumes,
        'literal_expressions':[['number',0.] for _ in range(8)],'literal_constants':{},'cases':{},
        'events':[list(row) for row in review.EVENTS],'times_source_seconds':times.tolist(),
        'checkpoint_fields':list(review.CHECKPOINT_FIELDS),'accepted_steps':4,
        'source_stage_passed':True,'precedes_final_checks_and_publication':True,'case_diagnostics':{}}
    arrays={};streams={};old={}
    for case in CASES:
        values = {'constructor_C0':C0,'coordinate_scales':scales,'solver_Q0':Q0,'entry_C0':entry,
            'times':times,'solver_coordinates':Q,'full_concentrations':full,
            'point_birth_rates':np.zeros((11,8)),'literal_birth_rates':np.zeros((11,8)),
            'point_direct_qprime':np.zeros((11,922)),'point_reduced_qprime':np.zeros((11,922)),
            'quadrature_amounts':np.zeros(9),'quadrature_errors':np.zeros(9),
            'quadrature_evaluations':np.full(9,21,dtype='<u8'),
            'last_solver_time':np.array([86400.]),'last_solver_coordinates':Q[-1]}
        arrays.update({case+'_'+key:value.copy() for key,value in values.items()})
        ownheader=header(case);ownheader['coordinate_scales']=[float(scales[kept[0]]),float(scales[kept[1]])]
        body=encoded(ownheader)
        streams[case]=b'VHCDBF1\n'+struct.pack('<I',len(body))+body+packed_record(D=((float(Q[0,0]),float(Q[0,1])),(0.,0.)))
        metadata['cases'][case]={'qconstants':{'kappa':0.,'Km':1.,'source_volume':2.,
            'concentration_unit':'nM','clock_unit':'source_second','provenance':'native_dusp6_dense_source_v1/'+case},
            'projection_indices':[0,1],'projected_coordinate_scales':ownheader['coordinate_scales'],
            'runtime_constant_identity':{'count':0,'sha256':review.sha(b'[]')}}
        old[case]=full[:,:1202].copy()
    bindings={'species':species,'kept_indices':kept,'promoter_rows':rows,
        'promoter_parameters':parameters,'promoter_volumes':volumes,
        'literal_expressions':metadata['literal_expressions'],'literal_constants':{},
        'cases':{case:{'constructor_C0':C0,'coordinate_scales':scales,
            'qconstants':metadata['cases'][case]['qconstants'],
            'runtime_constant_identity':metadata['cases'][case]['runtime_constant_identity']} for case in CASES}}
    return streams,arrays,metadata,old,bindings


def test_full_four_case_engine_free_replay_and_failed_source_never_promote():
    streams,arrays,metadata,old,bindings=manufactured_complete_evidence()
    oracle=review.load_oracle()
    report=review.replay_complete(streams,arrays,metadata,old,bindings,oracle,source_passed=True)
    assert report['passed'] and report['replay_complete'] and report['numerical_criteria_passed']
    assert report['cases']==4 and report['checkpoint_members']==64 and report['point_witness_coordinates']==40568
    assert report['accepted_steps']==4 and report['BDF_or_native_engine_calls']==0
    failed=review.replay_complete(streams,arrays,metadata,old,bindings,oracle,source_passed=False)
    assert not failed['passed'] and failed['replay_complete'] and failed['numerical_criteria_passed']
    assert failed['source_stage_passed'] is False
    altered={name:value.copy() for name,value in arrays.items()}
    altered[CASES[0]+'_point_reduced_qprime'][0,0]=-0.
    with pytest.raises(ValueError,match='QPRIME'):review.replay_complete(streams,altered,metadata,old,bindings,oracle,source_passed=True)
    altered={name:value.copy() for name,value in arrays.items()};altered[CASES[0]+'_literal_birth_rates'][0,0]=1.
    with pytest.raises(ValueError,match='LITERAL'):review.replay_complete(streams,altered,metadata,old,bindings,oracle,source_passed=True)
    oneulp={name:value.copy() for name,value in arrays.items()}
    oneulp[CASES[0]+'_last_solver_coordinates'][0]=np.nextafter(oneulp[CASES[0]+'_last_solver_coordinates'][0],np.inf)
    assert review.replay_complete(streams,oneulp,metadata,old,bindings,oracle,source_passed=True)['passed']
    for bad in (np.nan,1.):
        changed={name:value.copy() for name,value in arrays.items()}
        changed[CASES[0]+'_last_solver_coordinates'][0]=bad
        with pytest.raises(ValueError,match='LAST_SOLVER_ENDPOINT'):
            review.replay_complete(streams,changed,metadata,old,bindings,oracle,source_passed=True)
    partial={name:value for name,value in arrays.items() if not name.endswith('_point_birth_rates')}
    with pytest.raises(ValueError,match='NAMESPACE'):review.replay_complete(streams,partial,metadata,old,bindings,oracle,source_passed=False)


def test_closed_sbml_structure_and_frozen_approval_graph_are_independently_bound():
    xml=b'''<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:m="http://www.w3.org/1998/Math/MathML"><model><listOfUnitDefinitions><unitDefinition id="substance"><listOfUnits><unit kind="mole" exponent="1" scale="-9" multiplier="1"/></listOfUnits></unitDefinition></listOfUnitDefinitions><listOfCompartments><compartment id="C" size="2" constant="true"/></listOfCompartments><listOfSpecies><species id="m_DUSP6" compartment="C" initialConcentration="0.1"/><species id="EIF4E" compartment="C" initialConcentration="0.2"/></listOfSpecies><listOfParameters><parameter id="k" value="0.1" constant="true"/></listOfParameters><listOfReactions><reaction id="vTL92"><kineticLaw><m:math><m:apply><m:times/><m:ci>k</m:ci><m:ci>m_DUSP6</m:ci><m:apply><m:divide/><m:ci>EIF4E</m:ci><m:apply><m:plus/><m:cn>0.2</m:cn><m:ci>EIF4E</m:ci></m:apply></m:apply></m:apply></m:math></kineticLaw></reaction></listOfReactions></model></sbml>'''
    source=review.parse_source_structure(xml)
    assert source['species']==['m_DUSP6','EIF4E'] and source['initial']==[.1,.2]
    assert source['reactions']['vTL92']==['*',['name','k'],['name','m_DUSP6'],['/',['name','EIF4E'],['+',['number',.2],['name','EIF4E']]]]
    with pytest.raises(ValueError):review.parse_source_structure(xml.replace(b'constant="true"',b'constant="false"',1))
    with pytest.raises(ValueError):review.parse_source_structure(xml.replace(b'<listOfSpecies>',b'<listOfRules/><listOfSpecies>'))
    with pytest.raises(ValueError):review.parse_source_structure(xml.replace(b'<m:times/>',b'<m:sin/>'))
    draft={'status':'DRAFT','approval_sha256':{},'metadata_contract_sha256':'3'*64,'input_sha256':{'producer':'4'*64}}
    approvals={'root':'5'*64,'peer':'6'*64};final={**draft,'status':'FROZEN','approval_sha256':approvals}
    peer={'passed':True,'draft_sha256':'7'*64,'metadata_contract_sha256':'3'*64}
    root={**peer,'peer_sha256':'6'*64,'producer_sha256':'4'*64}
    assert review.check_approval_graph(final,draft,root,peer,draft_sha='7'*64,peer_sha='6'*64,
        root_path='root',peer_path='peer',producer_path='producer')
    bad=json.loads(encoded(final));bad['input_sha256']['producer']='8'*64
    with pytest.raises(ValueError):review.check_approval_graph(bad,draft,root,peer,draft_sha='7'*64,peer_sha='6'*64,
        root_path='root',peer_path='peer',producer_path='producer')


def test_final_preservation_checks_all_run_and_never_promote_a_failed_source(monkeypatch):
    called=[]
    def check(name,fail=False):
        def run():
            called.append(name)
            if fail:raise ValueError('manufactured mutation')
            return True
        return run
    flags,errors=review.run_postchecks({'public':check('public',True),'raw':check('raw'),'cache':check('cache'),'libraries':check('libraries')})
    assert called==['public','raw','cache','libraries'] and flags=={'public':False,'raw':True,'cache':True,'libraries':True}
    assert errors['public']['message_sha256']==hashlib.sha256(b'manufactured mutation').hexdigest()
    receipt=review.bounded_review({'passed':False,'source_stage_passed':False,'numerical_criteria_passed':False,
        'failure':{'message':'original failure'},'extra':'x'*20000})
    assert len(receipt)<=8192 and json.loads(receipt)['passed'] is False
    assert json.loads(receipt)['pre_publication_failure']=={'message':'original failure'}
    assert review.sha(review.encoded(review.metadata_contract()))==review.METADATA_SHA256
    for source_passed,expected in ((False,False),(True,True)):
        record={'source_stage_passed':source_passed,'replay_complete':True,'numerical_criteria_passed':True,
            'preservation_passed':True,'failure':None}
        answer=review.final_verdict(record)
        assert answer['passed'] is expected and answer['source_stage_accepted'] is expected
        assert answer['preservation_passed'] is True


    contract=review.metadata_contract()
    pins={name:review.FIXED_PINS.get(name,'a'*64) for name in review.INPUTS}
    plan={**contract,'schema':'native_dusp6_dense_source_plan_v1','phase':review.PHASE,
        'metadata_contract_sha256':review.METADATA_SHA256,'maximum_code_bytes':4194304,
        'maximum_raw_bytes':3670016,'raw_complete_forecast_bytes':3606526,
        'input_sha256':pins,'approval_sha256':{review.ROOT_REVIEW:'b'*64,review.PEER_REVIEW:'c'*64,'../unregistered-private':'d'*64}}
    seen=[]
    def identity(path,**_):
        name=str(path.relative_to(review.ROOT));seen.append(name)
        if name=='../unregistered-private':raise RuntimeError('unregistered path reached')
        return {'bytes':1,'sha256':{review.FINAL:'e'*64,review.RESULT:'f'*64,**pins,**plan['approval_sha256']}[name]}
    monkeypatch.setattr(review,'file_identity',identity)
    with pytest.raises(ValueError,match='EARLY_APPROVAL_SCOPE'):
        review.authenticate_public(plan,'e'*64,'f'*64)
    assert '../unregistered-private' not in seen
    unopened=[]
    def forbidden_reader():
        unopened.append('scientific scope opened')
        return {}
    checks={name:(lambda:review.baseline_unchanged(None,forbidden_reader,'BASELINE_UNAVAILABLE'))
        for name in ('raw','cache','libraries')}
    flags,errors=review.run_postchecks(checks)
    assert flags=={'raw':False,'cache':False,'libraries':False} and not unopened
    assert all(row['message']=='BASELINE_UNAVAILABLE' for row in errors.values())
    assert review.baseline_unchanged({'bytes':1},lambda:{'bytes':1},'CHANGED')=={'bytes':1}
