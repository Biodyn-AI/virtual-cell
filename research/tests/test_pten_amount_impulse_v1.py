"""Manufactured source rows/states only; no real catalogue/core/solver calls."""
import copy
from fractions import Fraction
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vhcell.resource_concentration_router import Pool
from vhcell.resource_stock_transaction import transact_event

PATH = Path(__file__).resolve().parents[1]/'scripts/run_pten_amount_impulse_v1.py'
SPEC = importlib.util.spec_from_file_location('pten_impulse_test_subject', PATH)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)
AA = 'ACDEFGHIKLMNPQRSTVWY'


def fixture(length=3):
    amino = {aa: ('free_'+aa, 'charged_'+aa, 'empty_'+aa, aa) for aa in AA}
    currencies = {role: (role+'_native', 'synthetic', 0) for role in ('ATP', 'AMP', 'PPi', 'GTP', 'GDP', 'Pi', 'water', 'proton')}
    rows = []
    for aa, (free, charged, empty, _) in amino.items():
        terms = {free: -1, charged: 1, empty: -1, 'ATP_native': -1, 'AMP_native': 1, 'PPi_native': 1}
        producer = {'reaction': 'CHARGE_'+aa, 'native_charger': True, 'direction': 'forward',
            'boundary': False, 'charged_coefficient_in_direction': 1, 'stoichiometry': terms}
        alternatives = [{'reaction': 'SYNTHETIC_ALTERNATIVE', 'native_charger': False}] if aa == 'R' else []
        rows.append({'aa': aa, 'charged_id': charged, 'empty_id': empty, 'producers': [producer, *alternatives]})
    source = {'models': [{'model': 'Human2_Ham', 'amino_acids': rows}]}
    reference = {'event': 'PTEN_protein', 'kind': 'protein', 'reference': 'SYNTHETIC',
        'length': length, 'counts': {aa: length if aa == 'A' else 0 for aa in AA}, 'sequence_sha256': 'f'*64}
    return reference, amino, currencies, source


def compiled(length=3):
    return worker.compile_recipe(*fixture(length), context='Human2_Ham')


def prepared(length=3, **changes):
    arguments = {'q0': .01, 'volume': .5, 'pulse_source_seconds': 60,
        'state_order': ('ATP','ADP','AMP','Phosphate','NTP','NDP','Untouched','PPi_accounting'),
        'concentrations': [1.,.2,.1,.4,1.,.3,-0.,0.], 'Pool': Pool, 'transact': transact_event}
    arguments.update(changes)
    return worker.prepare_impulse(compiled(length), **arguments)


@pytest.mark.parametrize('length', [1, 3, 403])
def test_full_charger_columns_before_cancellation_and_source_formula(length):
    recipe = compiled(length); net = dict(recipe['net_terms'])
    assert net['ATP_native'] == -length and net['AMP_native'] == net['PPi_native'] == length
    assert net.get('GTP_native', 0) == -2*(length-1)
    assert net.get('GDP_native', 0) == net.get('Pi_native', 0) == 2*(length-1)
    assert net['water_native'] == -(2*length-1) and net['proton_native'] == 3*length-2
    assert net['free_A'] == -length
    assert len(recipe['chargers']) == 20 and recipe['tRNA_cancellation_verified'] is True
    assert all(coefficient == 0 for _, coefficient in recipe['cancelled_tRNA_terms'])
    assert recipe['gross_tRNA_availability_proven'] is False
    assert recipe['non_native_producer_pointers'] == [['R', 'SYNTHETIC_ALTERNATIVE']]
    assert len(recipe['uncancelled_terms']) > len(recipe['net_terms'])


def test_native_extras_missing_duplicate_and_wrong_charged_roles_fail_closed():
    for mutation in ('extra','duplicate','missing','wrong'):
        reference, amino, currencies, source = fixture(); row = source['models'][0]['amino_acids'][0]
        if mutation == 'extra': row['producers'][0]['stoichiometry']['water_native'] = -1
        if mutation == 'duplicate': row['producers'].append(copy.deepcopy(row['producers'][0]))
        if mutation == 'missing': source['models'][0]['amino_acids'].pop()
        if mutation == 'wrong': row['charged_id'] = 'wrong'
        with pytest.raises(ValueError): worker.compile_recipe(reference, amino, currencies, source, context='Human2_Ham')


def test_exact_jump_moieties_boundaries_and_untouched_signed_zero():
    on, receipt = prepared(); transaction = receipt['transaction']; jump = receipt['jump']
    assert Fraction(transaction['requested_extent']) == Fraction.from_float(.01)*60
    assert receipt['source']['q0_binary64_hex'] == (.01).hex()
    assert Fraction(receipt['source']['volume_exact']) == Fraction.from_float(.5)
    assert transaction['limited'] is True
    changes = {row['state']: Fraction(row['change']) for row in transaction['stocks']}
    assert set(changes) == {'ATP','AMP','Phosphate','NTP','NDP','PPi_accounting'}
    assert changes['ATP']+changes['AMP'] == 0  # ADP delta is zero, not an amount stock.
    assert changes['NTP']+changes['NDP'] == 0
    assert 3*changes['ATP']+changes['AMP']+changes['Phosphate']+3*changes['NTP']+2*changes['NDP']+2*changes['PPi_accounting'] == 0
    assert Fraction(jump['delta_exact'][0]) == changes['ATP']/Fraction.from_float(.5)
    assert on[6].hex() == (-0.).hex() and jump['rounding_error'][6] == '0'
    assert transaction['boundary_obligations_proven'] is False and all(value >= 0 for value in on)
    _,tied = prepared(concentrations=[3.,.2,.1,.4,4.,.3,-0.,0.])
    assert {row['state'] for row in tied['transaction']['limiting_tracked_pools']} == {'ATP','NTP'}


def test_zero_and_unrepresentable_small_jump_are_not_amplified():
    before = [1.,.2,.1,.4,1.,.3,-0.,0.]
    on, receipt = prepared(q0=0.)
    assert [value.hex() for value in on] == [value.hex() for value in before]
    assert receipt['transaction']['applied_extent'] == '0'
    on, receipt = prepared(q0=1e-300)
    assert receipt['jump']['delta_exact'][0] != '0' and on[0] == before[0]
    assert receipt['jump']['rounding_error'][0] != '0'


@pytest.mark.parametrize('q0,volume,duration', [(True,.5,60),(float('nan'),.5,60),(-.1,.5,60),(.1,0.,60),(.1,float('inf'),60),(.1,.5,61)])
def test_invalid_source_scalars_and_unregistered_duration(q0, volume, duration):
    with pytest.raises(ValueError): prepared(q0=q0, volume=volume, pulse_source_seconds=duration)


def test_ppi_adapter_keeps_background_parameters_and_zero_sidecar_rhs():
    calls = []
    core = SimpleNamespace(STATE_NAMES=('ATP','AMP'), RATE_NAMES=('r',),
        rhs_minutes=lambda state, parameters: (calls.append((dict(state),dict(parameters))) or {'ATP':-1.,'AMP':1.}),
        rates=lambda state, parameters: {'r':state['ATP']})
    adapter = worker.augment_core(core); parameters = {'ATPase_Vmax':7.}
    assert adapter.STATE_NAMES == ('ATP','AMP','PPi_accounting')
    assert adapter.rhs_minutes({'ATP':2.,'AMP':1.,'PPi_accounting':3.},parameters) == {'ATP':-1.,'AMP':1.,'PPi_accounting':0.}
    assert calls == [({'ATP':2.,'AMP':1.},parameters)] and parameters == {'ATPase_Vmax':7.}
    assert adapter.rates({'ATP':2.,'AMP':1.,'PPi_accounting':3.},parameters) == {'r':2.}
    with pytest.raises(ValueError): adapter.rhs_minutes({'ATP':2.,'AMP':1.,'PPi_accounting':-1.},parameters)


def test_fake_six_solve_schedule_receipts_precede_on_solves_and_all_returns_saved(tmp_path):
    journal = SimpleNamespace(arrays={}, append=lambda arrays: journal.arrays.update({key:np.asarray(value).copy() for key,value in arrays.items()}))
    names = ('ATP','ADP','AMP','Phosphate','NTP','NDP','Untouched')
    core = SimpleNamespace(STATE_NAMES=names, RATE_NAMES=('r',), nominal_parameters=lambda: {'ATPase_Vmax':7.},
        nominal_initial_state=lambda: dict(zip(names,(1.,.2,.1,.4,1.,.3,-0.))),
        rhs_minutes=lambda state, parameters: {name:0. for name in state}, rates=lambda *_: {'r':0.})
    observed = []
    def solve_segment(np, solve, model, initial, parameters, label, grid, tolerance, journal, records):
        if label.endswith('_on'): assert label.split('_')[0]+'_impulse_receipt_json' in journal.arrays
        observed.append((label,dict(parameters))); states = np.repeat(np.asarray(initial)[:,None],len(grid),axis=1)
        journal.append({label+'_times':grid,label+'_states':states,label+'_rates':np.zeros((1,len(grid)))})
        return SimpleNamespace(y=states)
    record = {'segments':[]}
    trajectories, initial, parameters, receipts, adapter = worker.execute(np, None, core, journal, record, compiled(), q0=0., volume=.5,
        Pool=Pool, transact=transact_event, runtime={'solve_segment':solve_segment})
    assert len(observed) == 6 and sum(journal.arrays[label+'_states'].shape[1] for label,_ in observed) == 200
    assert len(journal.arrays) == 23 and all(parameters == {'ATPase_Vmax':7.} for _,parameters in observed)
    for accuracy in ('coarse','fine'):
        assert np.array_equal(journal.arrays[accuracy+'_off_states'][:,0],journal.arrays[accuracy+'_baseline_states'][:,-1])
        assert np.array_equal(journal.arrays[accuracy+'_on_states'],journal.arrays[accuracy+'_off_states'])
    raw = tmp_path/'manufactured.npz'; np.savez(raw,**journal.arrays)
    assessment = worker.assess(np,adapter,trajectories,initial,parameters,raw,receipts)
    assert assessment['passed'] is True and assessment['returned_records'] == 200
    assert assessment['response_resolution']['classification'] == 'weak_or_unresolved'
    for accuracy in ('coarse','fine'):
        trajectories[accuracy+'_on'][-1,-1] = .1
    changed = worker.assess(np,adapter,trajectories,initial,parameters,raw,receipts)
    assert changed['passed'] is False and changed['maximum_scaled_errors']['formal_phosphate'] > 1


def test_invalid_identity_registry_aliases_are_rejected_before_recipe():
    reference, amino, currencies, source = fixture()
    currencies['AMP'] = currencies['ATP']
    with pytest.raises(ValueError): worker.compile_recipe(reference,amino,currencies,source,context='Human2_Ham')


def test_all_exposed_partial_solver_states_and_rate_prefix_are_durable(tmp_path):
    runtime = worker.runtime_helpers()
    journal = runtime['ArrayJournal'](np,tmp_path/'partial.npz',maximum_bytes=131072)
    core = SimpleNamespace(STATE_NAMES=('ATP',), RATE_NAMES=('r',), rhs_minutes=lambda *_:{'ATP':0.})
    def rates(state,parameters):
        if state['ATP'] < 0: raise ValueError('Manufactured bad returned state')
        return {'r':state['ATP']}
    core.rates = rates
    def solve(*args,**kwargs):
        return SimpleNamespace(success=False,message='Manufactured partial return',nfev=1,njev=0,nlu=0,
            t=np.asarray([0.,1.]),y=np.asarray([[1.,-1.]]))
    records = []
    with pytest.raises(ValueError): runtime['solve_segment'](np,solve,core,[1.],{},'coarse_baseline',
        np.asarray([0.,1.,2.]),{'rtol':1e-10,'atol':1e-13},journal,records)
    with np.load(tmp_path/'partial.npz',allow_pickle=False) as saved:
        assert saved['coarse_baseline_states'].tolist() == [[1.,-1.]]
        assert saved['coarse_baseline_times'].tolist() == [0.,1.]
        assert saved['coarse_baseline_rates'].tolist() == [[1.]]
    assert records[0]['solver_returned'] is True and records[0]['rate_columns'] == 1


def test_bounded_failure_context_and_late_verdict_never_promote():
    record = {'passed':True,'failure':None,'schema':'manufactured'}
    worker.fail(record,'MANUFACTURED',ValueError('original'))
    worker.fail(record,'FINAL',TimeoutError('later'),field='final_check_failure')
    assert record['passed'] is False and record['failure']['message'] == 'original'
    record['oversized'] = 'x'*60000
    payload = worker.bounded_result(record)
    reduced = worker.json.loads(payload)
    assert reduced['passed'] is False and reduced['failure']['code'] == 'RESULT_CAP'
    assert reduced['prior_failure'] == record['failure']


def test_generated_extreme_rational_receipt_fits_registered_byte_boundary(tmp_path):
    reference, amino, currencies, inventory = fixture(403)
    reference['counts'] = {aa:20 for aa in AA}; reference['counts']['Y'] += 3
    recipe = worker.compile_recipe(reference,amino,currencies,inventory,context='Human2_Ham')
    names = (*worker.static_core_names()[0],'PPi_accounting')  # Source keys only; no defaults.
    concentrations = [float.fromhex('0x1.0000000000001p-1000')]*28
    concentrations[names.index('ATP')] = float.fromhex('0x0.0000000000001p-1022')
    concentrations[-1] = 0.
    _,receipt = worker.prepare_impulse(recipe,q0=.01,volume=.5,pulse_source_seconds=60,
        state_order=names,concentrations=concentrations,Pool=Pool,transact=transact_event)
    assert len(worker.encoded(receipt)) <= 65536
    assert receipt['transaction']['full_requested_pulse_applied'] is False
    assert receipt['transaction']['limiting_tracked_pools'][0]['state'] == 'ATP'
    journal = worker.runtime_helpers()['ArrayJournal'](np,tmp_path/'full_forecast.npz',maximum_bytes=131072)
    journal.append({'initial':np.asarray(concentrations,dtype=np.float64)})
    for accuracy in ('coarse','fine'):
        journal.append({accuracy+'_impulse_initial':np.asarray(concentrations,dtype=np.float64),
            accuracy+'_impulse_receipt_json':np.frombuffer(worker.encoded(receipt),dtype=np.uint8)})
        for phase,columns in (('baseline',20),('off',40),('on',40)):
            journal.append({accuracy+'_'+phase+'_times':np.arange(columns,dtype=np.float64),
                accuracy+'_'+phase+'_states':np.arange(28*columns,dtype=np.float64).reshape(28,columns)/997,
                accuracy+'_'+phase+'_rates':np.arange(17*columns,dtype=np.float64).reshape(17,columns)/991})
    assert len(journal.keys) == 23 and (tmp_path/'full_forecast.npz').stat().st_size <= 131072


def test_static_profile_rejects_declared_science_changes_without_model_calls():
    contract = worker.contracts()
    plan = dict(worker.profile_contract(),status='DRAFT',input_sha256={name:'f'*64 for name in worker.INPUTS},
        protocol=copy.deepcopy(worker.PROTOCOL),criteria=copy.deepcopy(worker.CRITERIA),
        hypotheses=copy.deepcopy(contract['hypotheses']),contrast=contract['contrast'],
        request_definition=copy.deepcopy(worker.REQUEST_DEFINITION))
    worker.require_plan(plan,frozen=False)
    plan['protocol']['pulse_source_seconds'] = 61
    with pytest.raises(ValueError): worker.require_plan(plan,frozen=False)
