"""Manufactured saved arrays/proofs only; no source snapshot or native calls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

from vhcell import all_birth_invariants as view


def encoded(value):
    return (json.dumps(value, separators=(',', ':'))+'\n').encode()


def fixture():
    genes = {i: 'G'+str(i) for i in range(1, 142)}
    events = []
    for kind, indices in [('RNA', range(1, 142)), ('protein', [i for i in range(1, 142) if i not in (27, 28, 29, 30)])]:
        for i in indices:
            events.append({'name': genes[i]+'_'+kind, 'gene': genes[i],
                'reaction': ('vTC' if kind == 'RNA' else 'vTL')+str(i),
                'product': 'm_'+genes[i] if kind == 'RNA' else 'P'+str(i),
                'extent_compartment': 'Cytoplasm', 'product_compartment': 'Cytoplasm'})
    proof = {'schema': 'source_invariant_registry_v1', 'passed': True,
        'source_sha256': view.SOURCE_SHA256, 'all_pins_unchanged_before_after': True,
        'counts': {'source_species': 1196, 'stationary_promoter_pairs': 141,
            'constant_promoter_coordinates': 282, 'nonzero_balanced_gross_flow_pairs': 140,
            'zero_gross_flow_pairs': 1, 'zero_RNA_invariants': 18, 'zero_birth_columns': 36},
        'zero_RNA_columns': ['index', 'gene', 'decay_parameter', 'decay_fraction', 'compartment',
            'translation_product', 'TC_fixed_zero_parameters', 'translation_zero_on_regular_domain'],
        'zero_transcription_indices': list(view.ZERO_INDICES), 'zero_initial_RNA_obstructions': [],
        'zero_RNA_rows': [[i, genes[i], 'k'+str(2861+i), '0' if i == 31 else '1/100', 'Cytoplasm',
            'P'+str(i), ['k'+str(2720+i)+'_1', 'k'+str(2720+i)+'_2'], True] for i in view.ZERO_INDICES]}
    payload = encoded(proof)
    zero_columns = [j for j, e in enumerate(events) if int(e['reaction'][3:]) in view.ZERO_INDICES]
    raw = np.full((6, 10, 278), 2., dtype='<f8'); raw[:, :, 1] = -0.
    raw[:, :, zero_columns] = np.resize(np.array([9., -1e-60, -0., 0.]), (6, 10, 36))
    flags = np.where(raw < 0, 4, 0).astype(np.uint8)
    flags[:, :, zero_columns] |= 8
    return raw, flags, events, payload, zero_columns


def derive(raw, flags, events, payload):
    with patch.object(view, 'PROOF_SHA256', hashlib.sha256(payload).hexdigest()):
        return view.derive_all_births(raw, flags, events, payload)


def test_all_signs_all2160_entries_are_zero_other242_bits_and_flags_unchanged():
    raw, flags, events, payload, columns = fixture()
    original, original_flags = raw.copy(), flags.copy()
    derived, report = derive(raw, flags, events, payload)
    assert report['passed'] is True and report['raw_snapshot_audit_passed'] is False
    assert report['substituted_cells'] == 2160 and report['unchanged_columns'] == 242
    assert report['positive_cells_before'] > 0 and report['negative_cells_before'] > 0
    assert report['old_eight_unchanged'] is True
    np.testing.assert_array_equal(derived[:, :, columns].view(np.uint64), np.zeros((6, 10, 36), dtype='<f8').view(np.uint64))
    others = [i for i in range(278) if i not in columns]
    np.testing.assert_array_equal(derived[:, :, others].view(np.uint64), raw[:, :, others].view(np.uint64))
    np.testing.assert_array_equal(raw.view(np.uint64), original.view(np.uint64))
    np.testing.assert_array_equal(flags, original_flags)
    assert report['raw_array_sha256'] != report['derived_array_sha256']
    assert report['raw_flag_array_sha256'] == hashlib.sha256(flags.tobytes()).hexdigest()


@pytest.mark.parametrize('mode', ['nan_inside', 'inf_outside', 'arithmetic_inside', 'negative_outside',
    'input_outside', 'unknown_flag', 'unflagged_negative', 'wrong_shape', 'complex', 'wrong_dtype'])
def test_undefined_values_and_other_domain_failures_are_never_silenced(mode):
    raw, flags, events, payload, columns = fixture(); outside = next(i for i in range(278) if i not in columns)
    if mode == 'nan_inside': raw[0, 0, columns[0]] = np.nan; flags[0, 0, columns[0]] = 2
    elif mode == 'inf_outside': raw[0, 0, outside] = np.inf; flags[0, 0, outside] = 2
    elif mode == 'arithmetic_inside': flags[0, 0, columns[0]] |= 1
    elif mode == 'negative_outside': raw[0, 0, outside] = -1e-100; flags[0, 0, outside] = 4
    elif mode == 'input_outside': flags[0, 0, outside] = 8
    elif mode == 'unknown_flag': flags[0, 0, outside] = 16
    elif mode == 'unflagged_negative': flags[raw < 0] &= np.uint8(251)
    elif mode == 'wrong_shape': raw = raw[:, :, :-1]
    elif mode == 'complex': raw = raw.astype(complex)+1j
    else: flags = flags.astype(float)
    with pytest.raises(ValueError): derive(raw, flags, events, payload)


@pytest.mark.parametrize('mode', ['source', 'passed', 'row', 'TL_domain', 'coefficient', 'event_product', 'event_order'])
def test_exact_proof_and_source_column_mapping_are_required(mode):
    raw, flags, events, payload, columns = fixture(); proof = json.loads(payload)
    if mode == 'source': proof['source_sha256'] = 'b'*64
    elif mode == 'passed': proof['passed'] = False
    elif mode == 'row': proof['zero_RNA_rows'].pop()
    elif mode == 'TL_domain': proof['zero_RNA_rows'][0][-1] = False
    elif mode == 'coefficient': proof['zero_RNA_rows'][0][-2] = ['some_other_zero']
    elif mode == 'event_product': events[columns[0]]['product'] = 'foreign_RNA'
    else: events[0], events[1] = events[1], events[0]
    payload = encoded(proof)
    with pytest.raises(ValueError): derive(raw, flags, events, payload)


def test_unrecognized_proof_bytes_rejected_before_json_parsing():
    raw, flags, events, _, _ = fixture()
    with pytest.raises(ValueError, match='proof'):
        view.derive_all_births(raw, flags, events, b'not JSON or an authenticated proof')


def driver():
    path = Path(__file__).resolve().parents[1]/'scripts/derive_all_birth_invariants_v1.py'
    spec = importlib.util.spec_from_file_location('all_birth_driver_fixture', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_private_array_is_exclusive600_and_noncanonical_alias_rejected():
    worker = driver()
    with tempfile.TemporaryDirectory() as parent:
        prefix = Path(parent)/'fresh'; worker.create_private(prefix)
        original = np.array([-1., np.nan])
        worker.save_array(prefix, original)
        np.testing.assert_array_equal(np.load(prefix/'derived_births_mol_s.npy', allow_pickle=False), original)
        assert (prefix/'derived_births_mol_s.npy').stat().st_mode & 0o777 == 0o600
        assert prefix.stat().st_mode & 0o777 == 0o700
        with pytest.raises(FileExistsError): worker.save_array(prefix, original)
        with pytest.raises(FileExistsError): worker.create_private(prefix)
        alias = Path(parent)/'alias'; alias.symlink_to(Path(parent)/'missing')
        with pytest.raises(FileExistsError): worker.create_private(alias)


def test_script_mismatch_rejected_before_saved_input_access():
    worker = driver()
    with patch.object(worker, 'authenticate_inputs', side_effect=AssertionError('must not read saved inputs')):
        with pytest.raises(ValueError, match='script'):
            worker.run('0'*64)


def test_selected80_compatibility_uses_reaction_ids_with_four_missing_TL_slots():
    worker = driver(); raw, flags, events, payload, columns = fixture()
    derived, _ = derive(raw, flags, events, payload)
    lookup = {event['reaction']: i for i, event in enumerate(events)}
    erbb4 = [lookup['vTC61'], lookup['vTL61']]
    assert erbb4 == [60, 197]
    selected = erbb4+[i for i in range(278) if i not in columns][:78]
    expected = view.array_digest(derived[:, :, selected])
    with patch.object(worker, 'EXPECTED_SELECTED80_DATA_SHA256', expected):
        report = worker.selected_compatibility(derived, selected, columns, events)
        assert report['zero_overlap_columns'] == erbb4
        assert report['selected80_array_sha256'] == expected
        changed = derived.copy(); changed[0, 0, selected[-1]] += 1
        with pytest.raises(ValueError, match='grid'):
            worker.selected_compatibility(changed, selected, columns, events)
        extra_zero = next(i for i in columns if i not in erbb4)
        with pytest.raises(ValueError, match='overlap'):
            worker.selected_compatibility(derived, selected[:-1]+[extra_zero], columns, events)


def test_fresh_private_parent_must_not_be_an_alias():
    worker = driver()
    with tempfile.TemporaryDirectory() as parent:
        actual = Path(parent)/'actual'; actual.mkdir()
        alias = Path(parent)/'alias'; alias.symlink_to(actual, target_is_directory=True)
        with pytest.raises(ValueError, match='canonical'):
            worker.create_private(alias/'fresh')
        assert not (actual/'fresh').exists()


@pytest.mark.parametrize('failure', ['final_inventory', 'projected_resource'])
def test_late_guard_failure_still_writes_bounded_failure_receipt(failure):
    """A manufactured run never reads source files or creates a demand view."""
    worker = driver(); calls = []
    inputs = {'pins': {}, 'private': {'metadata.json': {'sha256': 'b'*64}}, 'events': [], 'proof_bytes': b'',
        'selected_columns': [], 'conditions': [], 'times': []}
    def resources(pending=0):
        calls.append(pending)
        if failure == 'projected_resource' and pending:
            raise ValueError('manufactured low memory')
        return {}
    def inventory(_):
        if failure == 'final_inventory':
            raise ValueError('manufactured inventory guard')
        return {'files': {}, 'logical_bytes': 0, 'allocated_bytes': 0}
    with tempfile.TemporaryDirectory() as parent, patch.multiple(worker,
        ROOT=Path(parent), PRIVATE=Path(parent)/'journal', OUTPUT='receipt.json', CODE=(), FILES=('receipt.json',)):
        from contextlib import ExitStack
        with ExitStack() as stack:
            mocks = {'digest': lambda _: 'a'*64, 'software_pins': lambda: {},
                'resources': resources, 'authenticate_inputs': lambda: inputs,
                'derive_all_births': lambda *args: (np.zeros((6, 10, 278)), {'substituted_columns': []}),
                'create_private': lambda _: None, 'save_array': lambda *args: None,
                'private_write': lambda *args: None, 'selected_compatibility': lambda *args: {'passed': True},
                'private_inventory': inventory}
            for name, replacement in mocks.items(): stack.enter_context(patch.object(worker, name, replacement))
            stack.enter_context(patch.object(worker.np, 'load', return_value=np.array([])))
            stack.enter_context(patch.object(worker.os, 'sched_setaffinity'))
            stack.enter_context(patch.object(worker.os, 'umask'))
            stack.enter_context(patch.object(worker.resource, 'setrlimit'))
            assert worker.run('a'*64) == 1
        receipt = json.loads((Path(parent)/'receipt.json').read_text())
        assert receipt['passed'] is False
        assert receipt['raw_snapshot_audit_passed'] is False
        assert len((Path(parent)/'receipt.json').read_bytes()) <= worker.PUBLIC_CAP
        assert ('private_inventory_failure' if failure == 'final_inventory' else 'final_resource_failure') in receipt
