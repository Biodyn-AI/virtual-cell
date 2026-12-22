"""A separately named exact-invariant birth view; never repair raw evidence."""
from fractions import Fraction
import hashlib
import json

import numpy as np

SOURCE_SHA256 = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
PROOF_SHA256 = '8400f1c4f5a5bb6c2ff5d5156c0a5311f7d6c482e264269e26404398b2886327'
ZERO_INDICES = (31, 44, 56, 57, 61, 62, 64, 67, 75, 76, 82, 113, 125, 129, 130, 134, 135, 141)
CONDITIONS = ('no_EGF', 'no_EGF_tight', 'EGF_1nM', 'EGF_1nM_tight',
    'EGF_1nM_SPRY2_TCoff', 'EGF_1nM_SPRY2_TCoff_tight')
OLD_REACTIONS = ('vTC102', 'vTL102', 'vTC92', 'vTL92', 'vTC68', 'vTL68', 'vTC81', 'vTL81')
ZERO_COLUMNS = ['index', 'gene', 'decay_parameter', 'decay_fraction', 'compartment',
    'translation_product', 'TC_fixed_zero_parameters', 'translation_zero_on_regular_domain']


def array_digest(array):
    return hashlib.sha256(np.asarray(array).tobytes(order='C')).hexdigest()


def authenticated_proof(payload):
    if not isinstance(payload, bytes) or hashlib.sha256(payload).hexdigest() != PROOF_SHA256:
        raise ValueError('Exact authenticated proof bytes required before parsing')
    proof = json.loads(payload)
    if (proof.get('schema') != 'source_invariant_registry_v1' or proof.get('passed') is not True
            or proof.get('source_sha256') != SOURCE_SHA256
            or proof.get('all_pins_unchanged_before_after') is not True
            or proof.get('counts', {}).get('zero_RNA_invariants') != 18
            or proof.get('counts', {}).get('zero_birth_columns') != 36
            or proof.get('zero_RNA_columns') != ZERO_COLUMNS
            or tuple(proof.get('zero_transcription_indices', ())) != ZERO_INDICES
            or proof.get('zero_initial_RNA_obstructions') != []
            or tuple(row[0] for row in proof.get('zero_RNA_rows', ())) != ZERO_INDICES):
        raise ValueError('Passed complete source-bound18-RNA/36-birth proof required')
    for row in proof['zero_RNA_rows']:
        if (len(row) != len(ZERO_COLUMNS) or not row[1] or row[2] != 'k'+str(2861+row[0])
                or Fraction(row[3]) < 0 or row[4] != 'Cytoplasm' or not row[5] or row[-1] is not True
                or not {'k'+str(2720+row[0])+'_1', 'k'+str(2720+row[0])+'_2'} <= set(row[-2])):
            raise ValueError('Exact fixed-zero coefficient, decay and ordinary-domain translation witnesses required')
    return proof


def _event_columns(events, proof):
    expected_order = ['vTC'+str(i) for i in range(1, 142)] + [
        'vTL'+str(i) for i in range(1, 142) if i not in (27, 28, 29, 30)]
    if (len(events) != 278 or [e['reaction'] for e in events] != expected_order
            or len({e['name'] for e in events}) != 278):
        raise ValueError('Exact all278 source event order required')
    for column, event in enumerate(events):
        kind = 'RNA' if column < 141 else 'protein'
        index = int(event['reaction'][3:]); gene = events[index-1]['gene']
        if (event['gene'] != gene or event['name'] != gene+'_'+kind
                or not isinstance(event['product'], str) or not event['product']
                or (kind == 'RNA' and event['product'] != 'm_'+gene)):
            raise ValueError('Source gene/own-RNA/product event binding required')
    lookup = {event['reaction']: column for column, event in enumerate(events)}
    columns = []
    for kind, prefix in [('RNA', 'vTC'), ('protein', 'vTL')]:
        for index, gene, decay, rate, compartment, protein, coefficients, domain in proof['zero_RNA_rows']:
            column = lookup[prefix+str(index)]; event = events[column]
            if (event['gene'] != gene or event['name'] != gene+'_'+kind
                    or event['product'] != ('m_'+gene if kind == 'RNA' else protein)
                    or event['extent_compartment'] != compartment):
                raise ValueError('Proved zero RNA/translation column has different source identity')
            columns.append(column)
    return columns, [lookup[name] for name in OLD_REACTIONS]


def derive_all_births(raw, raw_flags, events, proof_bytes):
    """Assign +0 to all36 proved columns at all60 stored case/time points.

    The caller authenticates the original arrays/metadata and their provenance.
    This pure operation preserves every other float bit and every original flag;
    the failed producer verdict is never promoted. Undefined inputs fail before
    substitution, including undefined values inside the proved-zero columns.
    """
    proof = authenticated_proof(proof_bytes)
    rates, flags = np.asarray(raw), np.asarray(raw_flags)
    if (rates.shape != (6, 10, 278) or rates.dtype != np.dtype('<f8')
            or flags.shape != rates.shape or flags.dtype != np.dtype('uint8')
            or not np.isfinite(rates).all() or np.any(flags & 0xf0) or np.any(flags & 3)
            or not np.array_equal((flags & 4) != 0, rates < 0)):
        raise ValueError('Complete finite float64/uint8 snapshot with exact flags required; undefined rates are not silenced')
    columns, old_columns = _event_columns(events, proof)
    others = [index for index in range(278) if index not in columns]
    if np.any(rates[:, :, others] < 0) or np.any(flags[:, :, others] != 0):
        raise ValueError('All other242 rates and actual source-input domains must already pass')
    derived = rates.copy(order='C')
    derived[:, :, columns] = 0.0
    if not np.array_equal(derived[:, :, others].view(np.uint64), rates[:, :, others].view(np.uint64)):
        raise ValueError('Other242 float bits changed')
    if not np.isfinite(derived).all() or np.any(derived < 0):
        raise ValueError('Derived view must be finite and nonnegative')
    before, after = rates[:, :, columns], derived[:, :, columns]
    old_raw = {name: array_digest(case[:, old_columns]) for name, case in zip(CONDITIONS, rates)}
    old_derived = {name: array_digest(case[:, old_columns]) for name, case in zip(CONDITIONS, derived)}
    if old_raw != old_derived:
        raise ValueError('Accepted first-eight projection changed')
    report = {'schema': 'all_birth_invariant_view_v1', 'passed': True,
        'proof_registry_sha256': PROOF_SHA256, 'source_sha256': SOURCE_SHA256,
        'raw_snapshot_audit_passed': False, 'raw_snapshot_failure_reclassified': False,
        'source_states_modified': False, 'raw_flags_modified': False, 'variant_generated': False,
        'substituted_columns': columns, 'substituted_cells': 2160, 'unchanged_columns': 242,
        'positive_cells_before': int(np.count_nonzero(before > 0)),
        'negative_cells_before': int(np.count_nonzero(before < 0)),
        'negative_input_cells_before': int(np.count_nonzero(flags[:, :, columns] & 8)),
        'bitwise_changed_cells': int(np.count_nonzero(before.view(np.uint64) != after.view(np.uint64))),
        'raw_array_sha256': array_digest(rates), 'derived_array_sha256': array_digest(derived),
        'raw_flag_array_sha256': hashlib.sha256(flags.tobytes(order='C')).hexdigest(),
        'old_eight_unchanged': True, 'old_eight_raw_sha256_by_case': old_raw,
        'old_eight_derived_sha256_by_case': old_derived,
        'column_columns': ['column', 'reaction', 'gene', 'product', 'minimum_before', 'maximum_before',
            'negative_cells_before', 'negative_input_cells_before'],
        'column_rows': [[column, events[column]['reaction'], events[column]['gene'], events[column]['product'],
            float(rates[:, :, column].min()), float(rates[:, :, column].max()),
            int(np.count_nonzero(rates[:, :, column] < 0)), int(np.count_nonzero(flags[:, :, column] & 8))]
            for column in columns],
        'interpretation': 'Uniform source-invariant demand scenario at stored points, not clipping or a physical/biological correction. Raw failed arrays/flags and other242 values remain unchanged; no ODE, costs, continuous bound or source isoform claim.'}
    return derived, report
