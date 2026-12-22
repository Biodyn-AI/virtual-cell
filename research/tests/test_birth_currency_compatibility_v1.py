"""Manufactured chemistry only; never compile the accepted reference catalogue."""
import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/inspect_birth_currency_compatibility_v1.py'
spec = importlib.util.spec_from_file_location('birth_currency_fixtures', SCRIPT)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

AA = 'ACDEFGHIKLMNPQRSTVWY'


def chemistry():
    aa = {letter: (f'free_{letter}c', f'charged_{letter}c', f'empty_{letter}c', letter)
          for letter in AA}
    currencies = {name: (name + 'c', 'manufactured', 0)
                  for name in ('ATP', 'AMP', 'PPi', 'GTP', 'GDP', 'Pi', 'water', 'proton')}
    ntps = {base: (base + 'TP', base + 'TP', 'manufactured', 0) for base in 'ACGU'}
    chargers = {letter: {free: -1, charged: 1, empty: -1,
                         'ATPc': -1, 'AMPc': 1, 'PPic': 1}
                for letter, (free, charged, empty, _) in aa.items()}
    return {'aa_bindings': aa, 'currencies': currencies, 'ntp_bindings': ntps,
            'ppi_binding': ('PPi', 'PPi', 'manufactured', 0),
            'chargers': chargers, 'producer_evidence': {'contexts': ['toyA', 'toyB'],
                'native_chargers_per_context': 20, 'alternate_producers': [],
                'receipt_sha256': '0' * 64}}


def basis():
    return {'states': ['ATP', 'ADP', 'AMP', 'Phosphate', 'NTP', 'NDP', 'Phenylalanine'],
            'clamped': ['Phenylalanine'], 'concentration_unit': 'M', 'time_unit': 'minute',
            'compartment': 'effective_cytosol', 'chemical_species_basis': 'unresolved'}


def reference(event='TOY_RNA', kind='RNA', counts=None, pointer=None):
    counts = counts or ({'A': 1} if kind == 'RNA' else {'A': 1})
    return {'event': event, 'kind': kind, 'reference': 'TOY.1', 'length': sum(counts.values()),
            'counts': counts, 'sequence_sha256': '1' * 64, 'pointer': pointer or [0, 0, kind]}


def registry(references):
    return {row['event']: {'compartment': 'Cytoplasm', 'gene': row['event'].rsplit('_', 1)[0],
                          'source_registry_row': i, 'shared_stock_writers': []}
            for i, row in enumerate(references)}


def public_report(ledger):
    plan = {**worker.profile_contract(), 'status': 'DRAFT',
            'input_sha256': dict.fromkeys(worker.INPUTS, '2' * 64),
            'approval_sha256': dict.fromkeys(worker.APPROVALS, '3' * 64),
            'metadata_contract_sha256': '4' * 64}
    report = worker.new_report(plan, '5' * 64)
    report.update(ledger=ledger, passed=True, all_public_pins_unchanged_after=True)
    return report


def test_one_base_retains_initiating_triphosphate():
    column = worker.resource_column(reference(), chemistry())
    assert column == {'ATPn': -1}


def test_literal_one_residue_translation_has_no_charging_atp():
    row = reference('TOY_protein', 'protein')
    column = worker.resource_column(row, chemistry())
    assert column == {'charged_Ac': -1, 'empty_Ac': 1, 'waterc': -1, 'protonc': 1}
    expanded = worker.resource_column(row, chemistry(), expand_charging=True)
    assert expanded == {'free_Ac': -1, 'ATPc': -1, 'AMPc': 1, 'PPic': 1,
                        'waterc': -1, 'protonc': 1}
    assert 'ADPc' not in expanded and not any('charged' in key or 'empty' in key for key in expanded)


def test_multiple_residue_costs_and_literal_notes_are_exact():
    row = reference('TOY_protein', 'protein', {'A': 2, 'F': 1})
    literal = worker.resource_column(row, chemistry())
    assert literal['GTPc'] == -4 and literal['GDPc'] == literal['Pic'] == 4
    assert literal['waterc'] == -5 and literal['protonc'] == 7
    expanded = worker.resource_column(row, chemistry(), expand_charging=True)
    assert expanded['ATPc'] == -3 and expanded['AMPc'] == expanded['PPic'] == 3
    assert expanded['free_Fc'] == -1


def test_primary_and_formal_charger_diagnostic_are_separate_and_unready():
    rows = [reference(), reference('TOY_protein', 'protein', {'F': 1})]
    report = worker.compile_ledger(rows, registry(rows), chemistry(), basis())
    assert report['ledger_integrity_passed'] is True
    assert report['complete_birth_join_ready'] is False
    assert report['primary']['full_columns_sha256'] != report['native_charger_diagnostic']['full_columns_sha256']
    assert report['primary']['full_columns_sha256'] == report['primary']['strict_residual_columns_sha256']
    assert report['strictly_identified_resource_terms'] == 0
    assert report['historical_PTEN_reference_substituted'] is False
    reason_text = ' '.join(report['blocker_definitions'])
    assert all(word in reason_text for word in ('PPi', 'generic_NTP', 'clamped', 'ATPase', 'volume'))
    assert report['native_charger_diagnostic']['unique_native_route_claimed'] is False


@pytest.mark.parametrize('kind,counts,needs_gtp,charger_diagnostic', [
    ('RNA', {'A': 1}, False, False), ('protein', {'A': 1}, False, True),
    ('RNA', {'G': 1}, True, False), ('protein', {'A': 2}, True, True)])
def test_event_blockers_depend_on_actual_terms(kind, counts, needs_gtp, charger_diagnostic):
    rows = [reference('TOY_' + kind, kind, counts)]
    report = worker.compile_ledger(rows, registry(rows), chemistry(), basis())
    mask = report['events'][0][-1]
    assert bool(mask & (1 << 7)) is needs_gtp
    assert bool(mask & (1 << 10)) is charger_diagnostic


@pytest.mark.parametrize('change', ['bool_count', 'length', 'negative', 'bad_base', 'duplicate'])
def test_reference_contract_rejects_malformed_or_duplicate_rows(change):
    rows = [reference()]
    if change == 'bool_count': rows[0]['counts'] = {'A': True}
    if change == 'length': rows[0]['length'] = 2
    if change == 'negative': rows[0]['counts'] = {'A': -1}
    if change == 'bad_base': rows[0]['counts'] = {'T': 1}
    if change == 'duplicate': rows *= 2
    with pytest.raises(ValueError): worker.compile_ledger(rows, registry(rows), chemistry(), basis())


def test_every_resource_is_retained_even_when_label_overlap_exists():
    row = reference('TOY_protein', 'protein', {'F': 1})
    report = worker.compile_ledger([row], registry([row]), chemistry(), basis())
    assert report['primary']['nonzero_resource_terms'] == 4
    assert report['native_charger_diagnostic']['nonzero_resource_terms'] == 6
    defs = {entry[0]: entry for entry in report['resource_basis']}
    assert defs['free_Fc'][3] == 'Phenylalanine'
    assert report['resource_identity_status_definitions'][defs['free_Fc'][4]] == 'clamped_not_consumable'
    assert defs['PPic'][3] is None
    assert defs['GTPc'][3] is None  # The generic NTP coordinate is not a GTP pool.


def test_zero_coefficient_does_not_license_an_alias():
    broken = basis(); broken['chemical_species_basis'] = 'accepted'
    with pytest.raises(ValueError, match='KINETIC_BASIS'):
        worker.compile_ledger([reference()], registry([reference()]), chemistry(), broken)


def test_selected_charger_must_cancel_exactly_once():
    task = chemistry(); task['chargers']['A']['ATPc'] = -2
    with pytest.raises(ValueError, match='CHARGING'):
        worker.resource_column(reference('TOY_protein', 'protein'), task, expand_charging=True)


def test_reconstructable_pointers_and_order_are_hashed():
    rows = [reference(), reference('TOY_protein', 'protein')]
    first = worker.compile_ledger(rows, registry(rows), chemistry(), basis())
    changed = copy.deepcopy(rows); changed[0]['pointer'] = [1, 7, 'RNA']
    second = worker.compile_ledger(changed, registry(changed), chemistry(), basis())
    assert first['reference_manifest_sha256'] != second['reference_manifest_sha256']
    assert first['primary']['full_columns_sha256'] == second['primary']['full_columns_sha256']
    third = worker.compile_ledger(rows[::-1], registry(rows), chemistry(), basis())
    assert first['primary']['full_columns_sha256'] != third['primary']['full_columns_sha256']


def test_full_162_manufactured_forecast_and_canonical_hashes():
    rows = [reference(f'SYNTH{i:03}_' + ('RNA' if i % 2 == 0 else 'protein'),
                      'RNA' if i % 2 == 0 else 'protein',
                      {'A': 1234, 'C': 567} if i % 2 == 0 else dict.fromkeys(AA, 123),
                      [0 if i < 8 else 1 if i < 80 else 2, i, 'RNA' if i % 2 == 0 else 'protein'])
            for i in range(162)]
    report = worker.compile_ledger(rows, registry(rows), chemistry(), basis())
    assert len(report['events']) == 162
    assert report['RNA_events'] == report['protein_events'] == 81
    assert report['primary']['nonzero_resource_terms'] > 0
    assert len(worker.encoded(report)) <= 12000
    assert len(worker.encoded(public_report(report))) <= 32768
    assert worker.contract_digest(report) == hashlib.sha256(worker.encoded(report)).hexdigest()


def test_result_exclusive_and_failure_cap(tmp_path):
    report = public_report(None)
    report['unexpected_large_field'] = 'x' * 40000
    path = tmp_path / 'result.json'
    saved = worker.write_result(path, report)
    assert saved['passed'] is False and saved['failure']['code'] == 'RESULT_CAP'
    assert len(path.read_bytes()) <= 32768
    with pytest.raises(FileExistsError): worker.write_result(path, report)


def test_project_guard_never_walks_parent_artifacts(monkeypatch):
    monkeypatch.setattr(Path, 'rglob', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('NO_PARENT_WALK')))
    assert worker.resource_forecast({'project_upper_bound_after_remaining': 100,
        'maximum_project_path_visible_bytes': 1000,
        'filesystem_free_lower_bound_after_all_reserves': 200,
        'minimum_filesystem_free_bytes': 50, 'open_phases': {'ours': {'remaining_bytes': 10}},
        'reserved_future_output_bytes': 0}, 3, 0, phase='ours')['project_upper_bound'] == 100


def test_two_context_charging_evidence_retains_alternate_route():
    task = chemistry()
    models = []
    for context in ('toyA', 'toyB'):
        amino_acids = []
        for aa in AA:
            _, charged, empty, _ = task['aa_bindings'][aa]
            producer = {'reaction': 'native_' + aa, 'native_charger': True,
                'direction': 'forward', 'charged_coefficient_in_direction': 1,
                'boundary': False, 'stoichiometry': task['chargers'][aa]}
            amino_acids.append({'aa': aa, 'charged_id': charged, 'empty_id': empty, 'producers': [producer]})
        models.append({'model': context, 'amino_acids': amino_acids})
    alternate = {'reaction': 'ALT_Arg', 'native_charger': False, 'arbitrary_evidence': 'retained'}
    models[1]['amino_acids'][AA.index('R')]['producers'].append(alternate)
    receipt = {'models': models}
    chosen, evidence = worker.charging_contract(task['aa_bindings'], task['currencies'], receipt)
    assert chosen == task['chargers']
    assert evidence['alternate_producers'] == [{'context': 'toyB', 'aa': 'R', 'reaction': 'ALT_Arg',
        'pointer': [1, AA.index('R'), 1], 'record_sha256': worker.contract_digest(alternate)}]
    receipt['models'][1]['amino_acids'][0]['producers'][0]['stoichiometry'] = {'wrong': 1}
    with pytest.raises(ValueError, match='CHARGING_CHEMISTRY'):
        worker.charging_contract(task['aa_bindings'], task['currencies'], receipt)


def test_reference_source_adapter_preserves_v4_branch_and_count_pointers():
    def contract(i):
        return {'symbol': f'G{i:03}', 'RNA_accession': f'NM_{i}.1', 'protein_accession': f'NP_{i}.1',
            'RNA_length': 1, 'protein_length': 1, 'RNA_U_counts': {'A': 1}, 'AA_counts': {'A': 1},
            'RNA_U_sha256': '1' * 64, 'protein_sha256': '2' * 64}
    first = []
    for i in range(4):
        c = contract(i)
        for kind in ('RNA', 'protein'):
            first.append({'event': c['symbol'] + '_' + kind, 'kind': kind,
                'reference': c['RNA_accession' if kind == 'RNA' else 'protein_accession'],
                'length': 1, 'counts': {'A': 1}, 'sequence_sha256': ('1' if kind == 'RNA' else '2') * 64})
    encoding = {'contracts': [contract(i) for i in range(4, 40)]}
    shared = {'passed': True, 'metadata': {'reference_contracts': [contract(i) for i in range(40, 81)]}}
    expected = []
    for i in range(81):
        c = contract(i)
        expected.extend([[c['symbol'] + '_' + kind, kind,
            c['RNA_accession' if kind == 'RNA' else 'protein_accession'], 1,
            ('1' if kind == 'RNA' else '2') * 64] for kind in ('RNA', 'protein')])
    accepted = {'passed': True, 'references_columns': ['event', 'kind', 'reference', 'length', 'sequence_sha256'],
                'references_rows': expected}
    rows = worker.prepare_references({'references': first}, encoding, shared, accepted)
    assert len(rows) == 162 and rows[80]['pointer'] == [2, 0, 'RNA']
    assert rows[0]['reference'] == 'NM_0.1'
    accepted['references_rows'][0][2] = 'HISTORICAL_PTEN_MUST_NOT_REPLACE_V4'
    with pytest.raises(ValueError, match='V4_REFERENCE_BRANCH_CHANGED'):
        worker.prepare_references({'references': first}, encoding, shared, accepted)


def test_registry_adapter_preserves_compartment_and_shared_writers():
    rows = [reference('TOY_RNA'), reference('TOY_protein', 'protein')]
    original = {'passed_static_registry': True,
        'columns': ['gene', 'input_RNA_ENSEMBL', 'protein', 'rna_compartment', 'input_rna_compartment',
            'TC_extent_compartment', 'protein_compartment', 'TL_extent_compartment', 'EIF4E_dependency'],
        'rows': [['TOY', 'ENSEMBL', 'sharedStock', 1, 0, 1, 0, 0, 1]],
        'compartments': [{'id': 'Cytoplasm'}, {'id': 'Nucleus'}],
        'shared_stock_writers': {'sharedStock': [1, 7]}}
    mapped = worker.prepare_registry(original, rows)
    assert mapped['TOY_RNA']['compartment'] == 'Nucleus'
    assert mapped['TOY_protein']['compartment'] == 'Cytoplasm'
    assert mapped['TOY_protein']['shared_stock_writers'] == [1, 7]
    original['rows'][0][5] = True
    with pytest.raises(ValueError, match='REGISTRY_COMPARTMENT_CODE'):
        worker.prepare_registry(original, rows)


def test_static_kinetic_reader_does_not_evaluate_nominal_values():
    states = ['ATP', 'AMP', 'Phosphate', 'NTP', 'NDP', 'Phenylalanine'] + [f'X{i}' for i in range(21)]
    text = "_NOMINAL_INITIAL_STATE={" + ','.join(repr(name) + ':forbidden_call()' for name in states) + "}\n"
    text += "_REACTIONS={'toy':{'ATP':-1,'AMP':1}}\nCONCENTRATION_UNIT='M'\nTIME_UNIT='minute'\n"
    kinetic = worker.source_kinetic_basis(text)
    assert kinetic['states'] == states and 'Phenylalanine' in kinetic['clamped']
    with pytest.raises(ValueError): worker.source_kinetic_basis(text.replace("{'ATP':-1,'AMP':1}", 'forbidden_call()'))


def test_full_twenty_pin_profiles_fit_twelve_kibibytes():
    draft = {**worker.profile_contract(), 'status': 'DRAFT', 'registered_UTC': '2026-11-18T00:00:00+00:00',
        'input_sha256': dict.fromkeys(worker.INPUTS, '1' * 64), 'approval_sha256': {},
        'metadata_contract_sha256': '2' * 64}
    worker.require_plan(draft, frozen=False)
    frozen = {**draft, 'status': 'FROZEN', 'approval_sha256': dict.fromkeys(worker.APPROVALS, '3' * 64)}
    worker.require_plan(frozen)
    assert len(worker.INPUTS) == 20 and len(worker.PHASE_FILES) == 12
    assert len(worker.encoded(draft)) + len(worker.encoded(frozen)) + 1024 <= 12288


def test_selected_public_closure_entry_shapes():
    rows = [['opaque.npz', 100, '0' * 64], ['public.json', 7, '1' * 64]]
    assert worker.selected_public_entry({'entries': rows}, 'public.json') == [7, '1' * 64]
    assert worker.selected_public_entry({'entries': {'public.json': {'bytes': 7, 'sha256': '1' * 64}}},
                                        'public.json') == [7, '1' * 64]
    for invalid in (rows + [rows[1]], rows[:1]):
        with pytest.raises(ValueError): worker.selected_public_entry({'entries': invalid}, 'public.json')
