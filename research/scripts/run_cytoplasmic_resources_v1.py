#!/usr/bin/env python3
"""Eighty conditional reference costs on one common operator per context.

Only the explicitly proved ERBB4 zero manifold changes the derived request
view. The signed snapshot and its failed verdict remain immutable. Production
model construction/LP imports are confined to run(), after demand preservation.
"""
import argparse
from copy import deepcopy
from functools import lru_cache
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
PHASE = 'cytoplasmic_resources_v1'
RUN_DIRECTORY = 'runs/'+PHASE
PRIVATE = Path('/home/ubuntu/.cache/vhcell-cytoplasmic-resources-v1')
JOURNAL_CAP = 33554432
METADATA_CAP = 2097152
POLICY = 'results/resource_budget_phase_v41.json'
SOURCE = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
SNAPSHOT_PLAN = 'models/expression_snapshot_v2.json'
SNAPSHOT_SUMMARY = 'runs/expression_snapshot_v1/summary.json'
SNAPSHOT_REVIEW = 'results/expression_snapshot_saved_review_v1.json'
SNAPSHOT_CLOSURE = 'results/expression_snapshot_preservation_v1.json'
SNAPSHOT_LAUNCH = 'runs/expression_snapshot_v1_launch.json'
SNAPSHOT_EXIT = 'runs/expression_snapshot_v1_exit.json'
SNAPSHOT_PRIVATE = Path('/home/ubuntu/.cache/vhcell-expression-snapshot-v1')
ENCODING_PLAN = 'models/cytoplasmic_encoding_v1.json'
ENCODING_SUMMARY = 'runs/cytoplasmic_encoding_v1/summary.json'
ENCODING_REVIEW = 'results/cytoplasmic_encoding_saved_review_v1.json'
ENCODING_CLOSURE = 'results/cytoplasmic_encoding_preservation_v1.json'
SOURCE_CLOSURE = 'results/four_gene_expression_preservation_v1.json'
OLD_RESOURCE = 'models/four_gene_resources_v1.json'
OLD_CLOSURE = 'results/four_gene_resources_preservation_v1.json'
OLD_WORKER = 'scripts/run_four_gene_resources_v1.py'
CONTEXTS = ['Human2_Ham_QC', 'MCF10A_REGP']
COLUMNS = [12908, 6822]
ROWS = [8454, 4879]
CONDITIONS = ('no_EGF', 'no_EGF_tight', 'EGF_1nM', 'EGF_1nM_tight',
              'EGF_1nM_SPRY2_TCoff', 'EGF_1nM_SPRY2_TCoff_tight')
TIMES = (0., 360., 720., 1800., 3600., 7200., 14400., 28800., 57600., 86400.)
OLD_EVENTS = [dict(name=n, reaction=r, product=p) for n, r, p in zip(
    ('PTEN_RNA', 'PTEN_protein', 'DUSP6_RNA', 'DUSP6_protein', 'SPRY2_RNA',
     'SPRY2_protein', 'PIK3C2A_RNA', 'PIK3C2A_protein'),
    ('vTC102', 'vTL102', 'vTC92', 'vTL92', 'vTC68', 'vTL68', 'vTC81', 'vTL81'),
    ('m_PTEN', 'PTEN', 'm_DUSP6', 'MKP3', 'm_SPRY2', 'Sp', 'm_PIK3C2A', 'PI3K2'))]
APPROVALS = ('results/cytoplasmic_resources_root_review_v1.json',
             'results/cytoplasmic_resources_prelaunch_review_v1.json')
LIMITS = {'CPU_seconds': 1800, 'child_wall_seconds': 1980, 'whole_wall_seconds': 2010,
    'RSS_bytes': 3221225472, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}
FIXED_PINS = {
    POLICY: 'fabbfda564b10f83f2667c25dccb6d3e2a80da960682651dcc394bcaa7e82c5c',
    SOURCE: 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    SNAPSHOT_PLAN: 'c56a71966d5bfd2526d9dc0593d76e8b039786b8ab41fdaa5334d4c3c341fbc7',
    SNAPSHOT_SUMMARY: 'b19461d1da2fdd6b35b6db70e0864e8e1aa86e67970f8a59ddcc3e5b1b69cac0',
    SNAPSHOT_REVIEW: '989788b8c2bc498c112ad8ef1229e45b67f9fe69e4617191865710c37a968f06',
    SNAPSHOT_CLOSURE: 'f90337ec2d2f95114f700d10eb3b3cffe2d0d3b88741e2a9120726c7cc5ddec1',
    SNAPSHOT_LAUNCH: '11566be5108324ecf8207179c8f9c2d97643913e7b9d5b91d9564fb77463cd23',
    SNAPSHOT_EXIT: '681ec282f63a771856b286faba27c5e8c83071199886784d0f8a671b351aab14',
    ENCODING_PLAN: 'bc06fc350dabdc9b2a828143cbed1cd65e89792b959b1ab69d5b14166debb024',
    ENCODING_SUMMARY: '193a2a319050944a6017066b4a3a180969e8b62df2f9851998d389c08a0129ed',
    ENCODING_REVIEW: 'cfe4dfae2df66bd3d45fa215d7c561288c91f180679a7e142d7ac89164ff2b6e',
    ENCODING_CLOSURE: '8716ca3bbc58818cc0da0febb4446e488f21e0f131c6f35563caa7ac21ff0177',
    SOURCE_CLOSURE: 'f8219971d816482c927b4697029874288cdf39406400985c8e2b56854320b868',
    OLD_CLOSURE: '3be1e6f371058fb8674820bc5bb5ebde517f899dd5a6453982befccd48ec4607',
    OLD_WORKER: 'a0723c96eafc3e0bf79392c508838bf4ff97e5ae4adfef1770516b35e788dab9',
    'src/vhcell/erbb4_zero_demand.py': '10a1c857901626c6f860bb3795746c1f08c76b2085c20f992a8461102aada4fc',
    'tests/test_erbb4_zero_demand.py': '8f8a6bece12454a2f6d27cd55513ec96282e01b0bebbd7d0993b316b0be117b3',
    'docs/ERBB4_ZERO_DEMAND.md': 'efb4faf4111769259f36d648ab5b9e5935274d4792d04e53c273608f14bd485e',
}
INPUTS = (*FIXED_PINS, OLD_RESOURCE, 'scripts/run_expression_snapshot_v1.py',
    'src/vhcell/expression_snapshot.py',
    'scripts/run_cytoplasmic_resources_v1.py', 'tests/test_cytoplasmic_resources_v1.py',
    'docs/CYTOPLASMIC_RESOURCES_PLAN.md', 'scripts/launch_cytoplasmic_resources_v1.py',
    'tests/test_cytoplasmic_resources_launcher_v1.py',
    'code_history/review_cytoplasmic_resources_root_v1.py',
    'scripts/run_pten_coupling.py', 'scripts/reproduce_metabolism.py',
    'src/vhcell/__init__.py', 'src/vhcell/biosynthesis.py', 'src/vhcell/rna_biosynthesis.py',
    'src/vhcell/joint_resources.py', 'src/vhcell/metabolism.py', 'src/vhcell/linear_bounds.py',
    'scripts/run_python.py', 'scripts/supervise_lm_payloads.py', 'requirements.lock.txt')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def body(value):
    return (json.dumps(legacy().safe_json(value), separators=(',', ':'), allow_nan=False)+'\n').encode()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def legacy():
    if digest(ROOT/OLD_WORKER) != FIXED_PINS[OLD_WORKER]:
        raise ValueError('Accepted eight-owner wrapper changed')
    return load(ROOT/OLD_WORKER, 'accepted_eight_resource_metadata')


def snapshot_worker():
    return load(ROOT/'scripts/run_expression_snapshot_v1.py', 'accepted_signed_snapshot')


def inherited_pins():
    """Authenticate closed failed evidence as failed, never promote its verdict."""
    combined = dict(legacy().inherited_pins())
    for name in (OLD_CLOSURE, SOURCE_CLOSURE, SNAPSHOT_CLOSURE, ENCODING_CLOSURE):
        closure = read(ROOT/name)
        if closure.get('preservation_passed') is not True:
            raise ValueError('Closed prior evidence required: '+name)
        if name == SNAPSHOT_CLOSURE and (closure.get('snapshot_domain_passed') is not False
                or closure.get('independent_replay_passed') is not True):
            raise ValueError('The raw failed snapshot verdict must remain false')
        if name == ENCODING_CLOSURE and closure.get('all36_reference_encodings_passed') is not True:
            raise ValueError('All36 exact reference encodings required')
        for n, size, h in closure['entries']:
            if n in combined and combined[n] != h:
                raise ValueError('Conflicting inherited hash: '+n)
            combined[n] = h
    for name in (SNAPSHOT_PLAN, ENCODING_PLAN, OLD_RESOURCE):
        plan = read(ROOT/name)
        for mapping in (plan['input_sha256'], plan.get('approval_sha256', {})):
            for n, h in mapping.items():
                if n in combined and combined[n] != h:
                    raise ValueError('Conflicting inherited input: '+n)
                combined[n] = h
    return combined


def authenticate(plan):
    if any(plan['input_sha256'].get(n) != h for n, h in FIXED_PINS.items()):
        raise ValueError('Fixed source/history/budget pin changed')
    # Hash direct closures/plans before parsing their inherited dependency maps.
    for name, h in plan['input_sha256'].items():
        path = ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or digest(path) != h:
            raise ValueError('Changed direct pinned input: '+name)
    pins = inherited_pins()
    for name, h in plan['input_sha256'].items():
        if name in pins and pins[name] != h:
            raise ValueError('Conflicting direct input pin: '+name)
        pins[name] = h
    for name, h in pins.items():
        path = ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or digest(path) != h:
            raise ValueError('Changed pinned input: '+name)


def contracts():
    """Project metadata only: no raw snapshot, model import, LP or rate call."""
    for name in (SNAPSHOT_PLAN, ENCODING_PLAN, ENCODING_SUMMARY, ENCODING_REVIEW):
        if digest(ROOT/name) != FIXED_PINS[name]:
            raise ValueError('Reference/source metadata changed: '+name)
    sc = snapshot_worker().contracts()
    events = [{k: e[k] for k in ('name', 'reaction', 'product')} for e in sc['selected_events']]
    if len(events) != 80 or events[:8] != OLD_EVENTS or len({e['name'] for e in events}) != 80:
        raise ValueError('Exact80 source owners with accepted first8 required')
    prior = legacy().accepted_references()
    refs = deepcopy(prior)
    if len(prior) != 8 or [r['event'] for r in prior] != [e['name'] for e in OLD_EVENTS]:
        raise ValueError('Accepted first8 reference order changed')
    encoding = read(ROOT/ENCODING_PLAN)
    result, review = read(ROOT/ENCODING_SUMMARY), read(ROOT/ENCODING_REVIEW)
    if (encoding['status'] != 'FROZEN' or result.get('passed') is not True
            or result['protocol_sha256'] != FIXED_PINS[ENCODING_PLAN]
            or review.get('passed') is not True or review['summary_sha256'] != FIXED_PINS[ENCODING_SUMMARY]
            or review['protocol_sha256'] != FIXED_PINS[ENCODING_PLAN]
            or review.get('independent_records_replayed') != 36):
        raise ValueError('Accepted all36 independent encodings required')
    by_symbol = {c['symbol']: c for c in encoding['contracts']}
    owners = {o['gene']: o for o in sc['owners']}
    if len(by_symbol) != 36 or len(owners) != 40:
        raise ValueError('Unique36 new pairs and40 eligible owners required')
    expected_symbols = []
    for i in range(8, 80, 2):
        rna_event, protein_event = events[i:i+2]
        symbol = rna_event['name'][:-4]
        if rna_event['name'] != symbol+'_RNA' or protein_event['name'] != symbol+'_protein':
            raise ValueError('Paired RNA/protein owner ordering changed')
        expected_symbols.append(symbol)
        c, owner = by_symbol[symbol], owners[symbol]
        facts = result['batch']['records'][c['RNA_accession']]
        if facts.get('passed') is not True or any(facts['facts'].get(k) != v for k, v in c.items()):
            raise ValueError('Same-row accepted reference facts changed')
        if (owner['RNA'] != {'accession': c['RNA_accession'], 'length': c['RNA_length'], 'sha256': c['DNA_sha256']}
                or owner['protein_reference'] != {'accession': c['protein_accession'],
                    'length': c['protein_length'], 'sha256': c['protein_sha256']}):
            raise ValueError('Snapshot/reference pair identity differs')
        for event, kind, accession, length, counts, sha in (
            (rna_event, 'RNA', c['RNA_accession'], c['RNA_length'], c['RNA_U_counts'], c['RNA_U_sha256']),
            (protein_event, 'protein', c['protein_accession'], c['protein_length'], c['AA_counts'], c['protein_sha256'])):
            refs.append({'event': event['name'], 'kind': kind, 'reference': accession,
                'length': length, 'counts': dict(counts), 'sequence_sha256': sha})
    if set(expected_symbols) != set(by_symbol) or refs[:8] != prior:
        raise ValueError('All36 new references and immutable first8 required')
    for ref in refs:
        alphabet = set('ACGU' if ref['kind'] == 'RNA' else 'ACDEFGHIKLMNPQRSTVWY')
        if (type(ref['length']) is not int or ref['length'] <= 0
                or sum(ref['counts'].values()) != ref['length']
                or any(type(n) is not int or n < 0 for n in ref['counts'].values())
                or not set(ref['counts']) <= alphabet):
            raise ValueError('Exact canonical counted reference required')
    return {'events': events, 'references': refs,
        'snapshot_contract_sha256': read(ROOT/SNAPSHOT_PLAN)['contract_sha256']}


def profile_contract():
    c = contracts()
    return {'schema': PHASE, 'run_directory': RUN_DIRECTORY, 'limits': dict(LIMITS),
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': JOURNAL_CAP},
        'maximum_code_bytes': 524288,
        'project_output_caps': {'manifest.json': 16384, 'summary.json': 196608},
        'contract_sha256': hashlib.sha256(body(c)).hexdigest(),
        'event_order': [e['name'] for e in c['events']], 'contexts': CONTEXTS,
        'common_operator_shapes': dict(zip(CONTEXTS, [list(s) for s in zip(ROWS, COLUMNS)])),
        'conditions': list(CONDITIONS), 'times': list(TIMES), 'dry_mass_pg': 100,
        'request_definition': 'Pinned signed snapshot literal80 birth rates at60 saved states, then exact source-proved ERBB4 TC/TL zero substitution for all120entries regardless sign; other78 rates/flags and first8 hashes unchanged. No native-rate artifact, quadrature or80counter claim.',
        'sampled_maximum_definition': 'Componentwise maximum over exactly6x10 derived requests; no continuous biological ceiling.',
        'objective_scale': {'RNA': 'reference_length', 'protein': 1, 'compute_upper_bound': False},
        'fixed_zero_background': ['MAR13082', 'MAR10062'], 'witnesses_per_context': 142,
        'journal_contract': {'endpoint_vectors': 320, 'derived_arrays': 1, 'JSON_files': 164,
            'maximum_JSON_bytes': METADATA_CAP, 'duplicate_basis_or_compressed_export': False},
        'quality': 'Unchanged primal1e-9; all other79 task/drain coordinates literalzero; request-relative1e-10 and incremental1e-6; achieved endpoints, no exact-dual/maximality claim.'}


def require_plan(plan, frozen=True):
    if (any(plan.get(k) != v for k, v in profile_contract().items())
            or set(plan.get('input_sha256', {})) != set(INPUTS)
            or plan.get('status') not in ('DRAFT', 'FROZEN')
            or not isinstance(plan.get('phase_files'), list)
            or len(set(plan['phase_files'])) != len(plan['phase_files'])
            or any(Path(n).is_absolute() or '..' in Path(n).parts for n in plan['phase_files'])
            or not {RUN_DIRECTORY+'/manifest.json', RUN_DIRECTORY+'/summary.json'} <= set(plan['phase_files'])):
        raise ValueError('Exact80-owner metadata/dependencies/complete phase required')
    if frozen and (plan['status'] != 'FROZEN' or set(plan.get('approval_sha256', {})) != set(APPROVALS)):
        raise ValueError('Frozen root/peer approved resource protocol required')


def objective_scale(reference):
    return legacy().objective_scale(reference)


def requests(rates):
    a = np.asarray(rates, dtype=float)
    if a.shape != (80,) or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('Eighty finite independent nonnegative event rates required')
    return a*3.6e16  # mol/cell/s -> mmol/gDW/h at the explicit100pg profile.


def verify_rate_hashes(rates, expected):
    rates = np.asarray(rates)
    if rates.shape != (6, 10, 80) or rates.dtype != np.dtype('<f8') or set(expected) != set(CONDITIONS):
        raise ValueError('Exact6x10x80 float64 rate grids required')
    for name, values in zip(CONDITIONS, rates):
        if hashlib.sha256(values.copy(order='C').tobytes()).hexdigest() != expected[name]:
            raise ValueError('Rate grid hash changed: '+name)


def intake(plan):
    """Authenticate saved inputs and derive requests without importing models."""
    authenticate(plan)
    snapshot = snapshot_worker(); old_plan = read(ROOT/SNAPSHOT_PLAN)
    summary, review, ended = (read(ROOT/n) for n in (SNAPSHOT_SUMMARY, SNAPSHOT_REVIEW, SNAPSHOT_EXIT))
    if (summary.get('passed') is not False or review.get('passed') is not True
            or review.get('audited_snapshot_passed') is not False
            or review.get('all_rate_bits_equal') is not True or review.get('all_flag_bits_equal') is not True
            or review.get('scalar_rates_replayed') != 16680
            or review.get('summary_sha256') != FIXED_PINS[SNAPSHOT_SUMMARY]
            or review.get('protocol_sha256') != FIXED_PINS[SNAPSHOT_PLAN]
            or review.get('exit_sha256') != FIXED_PINS[SNAPSHOT_EXIT]
            or summary['assessment'].get('arithmetic_finite_gate') is not True
            or summary['accepted_eight_hashes_match'] is not True
            or ended.get('passed') is not False or ended.get('controller_returncode') != 1
            or ended.get('stop_reason') is not None or ended.get('owned_descendants_remaining_at_exit') != []
            or ended['launch_sha256'] != FIXED_PINS[SNAPSHOT_LAUNCH]):
        raise ValueError('Closed raw domain failure with exact independent arithmetic replay required')
    snapshot.require_plan(old_plan)
    source = snapshot.intake(old_plan)
    observed = snapshot.private_inventory(SNAPSHOT_PRIVATE)
    expected = summary['private_journal']
    if expected['path'] != str(SNAPSHOT_PRIVATE) or observed != {k: expected[k] for k in observed}:
        raise ValueError('Original signed snapshot inventory changed')
    metadata = read(SNAPSHOT_PRIVATE/'metadata.json'); sc = snapshot.contracts(); c = contracts()
    if (metadata['protocol_sha256'] != FIXED_PINS[SNAPSHOT_PLAN]
            or metadata['input_sha256'] != old_plan['input_sha256']
            or metadata['contract'] != sc or metadata['contract_sha256'] != c['snapshot_contract_sha256']
            or metadata['conditions'] != list(CONDITIONS) or metadata['times'] != list(TIMES)
            or metadata['source_inventory'] != source['source_inventory']
            or metadata['arithmetic_errors'] != []):
        raise ValueError('Signed snapshot order/provenance changed')
    full = np.load(SNAPSHOT_PRIVATE/'rates_mol_s.npy', allow_pickle=False)
    flags = np.load(SNAPSHOT_PRIVATE/'flags.npy', allow_pickle=False)
    raw = np.load(SNAPSHOT_PRIVATE/'selected_mol_s.npy', allow_pickle=False)
    if (full.shape != (6, 10, 278) or full.dtype != np.dtype('<f8') or not np.isfinite(full).all()
            or flags.shape != full.shape or flags.dtype != np.dtype('uint8') or np.any(flags & 3)
            or raw.shape != (6, 10, 80) or raw.dtype != np.dtype('<f8')
            or not np.array_equal(raw, full[:, :, sc['selected_columns']])):
        raise ValueError('Complete raw rate/flag grids changed')
    snapshot.verify_projection_hashes(raw, source['expected_old_eight_hashes'])
    from vhcell.erbb4_zero_demand import prove_erbb4_zero, derive_demands
    proof = prove_erbb4_zero((ROOT/SOURCE).read_bytes())
    derived, derivation = derive_demands(raw, flags[:, :, sc['selected_columns']], c['events'], proof)
    if derivation.get('passed') is not True or derived.shape != raw.shape or derived.dtype != raw.dtype:
        raise ValueError('Explicit exact-zero derived request gate failed')
    result = {'references': c['references'], 'events': c['events'], 'raw_rates': raw,
        'selected_flags': flags[:, :, sc['selected_columns']], 'derived_rates': derived,
        'proof': proof, 'derivation': derivation, 'observed_max': derived.max(axis=(0, 1)),
        'raw_rate_SHA256_by_case': {n: hashlib.sha256(a.tobytes(order='C')).hexdigest() for n, a in zip(CONDITIONS, raw)},
        'derived_rate_SHA256_by_case': {n: hashlib.sha256(a.tobytes(order='C')).hexdigest() for n, a in zip(CONDITIONS, derived)},
        'source_inventory': source['source_inventory'], 'snapshot_inventory': observed}
    snapshot.verify_projection_hashes(derived, source['expected_old_eight_hashes'])
    if snapshot.private_inventory(SNAPSHOT_PRIVATE) != observed or snapshot.source_inventory() != source['source_inventory']:
        raise ValueError('Read-only source/private bytes changed during intake')
    authenticate(plan)
    return result


def journal_budget(columns, block_bytes=4096):
    if (len(columns) != 2 or any(type(n) is not int or not 0 < n < 65536 for n in columns)
            or type(block_bytes) is not int or block_bytes <= 0):
        raise ValueError('Two bounded operator column counts required')
    vector_bytes = allocated = 0
    for n in columns:
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, {'descr': '<f8', 'fortran_order': False, 'shape': (n,)})
        size = len(header.getvalue())+8*n
        vector_bytes += 160*size
        allocated += 160*((size+block_bytes-1)//block_bytes)*block_bytes
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {'descr': '<f8', 'fortran_order': False, 'shape': (6, 10, 80)})
    derived = len(header.getvalue())+6*10*80*8
    allocated += ((derived+block_bytes-1)//block_bytes)*block_bytes
    # Flat485-file directory gets an explicit64KiB allocation reservation.
    allocated += METADATA_CAP+164*(block_bytes-1)+65536
    total = max(vector_bytes+derived+METADATA_CAP+65536, allocated)
    if total > JOURNAL_CAP:
        raise ValueError('Full uncompressed returned journal will not fit before LP')
    return {'returned_endpoint_vectors': 320, 'endpoint_vector_bytes': vector_bytes,
        'derived_demand_bytes': derived, 'metadata_files': 164, 'maximum_metadata_bytes': METADATA_CAP,
        'allocated_upper_bytes': allocated, 'total_upper_bytes': total, 'block_bytes': block_bytes}


def journal_inventory(prefix):
    prefix = Path(prefix)
    if prefix.is_symlink():
        raise ValueError('Private journal alias forbidden')
    if not prefix.exists():
        return {}
    st = prefix.stat()
    if not prefix.is_dir() or st.st_uid != os.getuid() or st.st_mode & 0o777 != 0o700:
        raise ValueError('Owned private directory700 required')
    allowed = {'manifest.json', 'demand_provenance.json', 'derived_demands_mol_s.npy',
        *(c+'_audits.json' for c in CONTEXTS),
        *(f'{c}_{i}.json' for c in CONTEXTS for i in range(80)),
        *(f'{c}_{i}_{k}.npy' for c in CONTEXTS for i in range(80) for k in ('zero', 'peak'))}
    entries = {}
    for path in prefix.iterdir():
        s = path.lstat()
        if (path.name not in allowed or path.is_symlink() or not path.is_file()
                or s.st_uid != os.getuid() or s.st_mode & 0o777 != 0o600 or s.st_nlink != 1):
            raise ValueError('Private regular600 single-link artifact required')
        entries[path.name] = {'bytes': s.st_size, 'allocated_bytes': s.st_blocks*512, 'sha256': digest(path)}
    if max(st.st_size+sum(r['bytes'] for r in entries.values()),
           st.st_blocks*512+sum(r['allocated_bytes'] for r in entries.values())) > JOURNAL_CAP:
        raise ValueError('Private logical/allocated32MiB cap')
    if sum(r['bytes'] for n, r in entries.items() if n.endswith('.json')) > METADATA_CAP:
        raise ValueError('Private metadata2MiB cap')
    return entries


def journal_usage(prefix):
    entries = journal_inventory(prefix)
    if not Path(prefix).exists():
        return 0
    st = Path(prefix).stat()
    return max(st.st_size+sum(r['bytes'] for r in entries.values()),
               st.st_blocks*512+sum(r['allocated_bytes'] for r in entries.values()))


def private_write(prefix, name, payload, metadata=False):
    entries = journal_inventory(prefix); target = Path(prefix)/name
    if target.exists() or target.is_symlink():
        raise FileExistsError('Private artifact already exists')
    if metadata and len(payload)+sum(r['bytes'] for n, r in entries.items() if n.endswith('.json')) > METADATA_CAP:
        raise ValueError('Private metadata cap before write')
    block = os.statvfs(prefix).f_frsize; st = Path(prefix).stat()
    if max(st.st_size+sum(r['bytes'] for r in entries.values())+len(payload),
           st.st_blocks*512+block+sum(r['allocated_bytes'] for r in entries.values())+
           ((len(payload)+block-1)//block)*block) > JOURNAL_CAP:
        raise ValueError('Remaining private cap cannot preserve full returned artifact')
    with os.fdopen(os.open(target, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), 'wb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    return journal_inventory(prefix)


def private_json(prefix, name, value):
    return private_write(prefix, name, body(value), metadata=True)


def save_array(prefix, name, value):
    a = np.asarray(value)
    if a.dtype.kind not in 'biufc' or a.nbytes > JOURNAL_CAP:
        raise ValueError('Unsupported or oversized numeric return cannot be preserved under cap')
    stream = io.BytesIO()
    np.lib.format.write_array(stream, a, version=(1, 0), allow_pickle=False)
    private_write(prefix, name, stream.getvalue())
    return {'shape': list(a.shape), 'dtype': str(a.dtype), 'sha256': digest(Path(prefix)/name)}


def save_demands(prefix, intake_result, protocol_sha):
    observed = save_array(prefix, 'derived_demands_mol_s.npy', intake_result['derived_rates'])
    private_json(prefix, 'demand_provenance.json', {'protocol_sha256': protocol_sha,
        'proof': intake_result['proof'], 'derivation': intake_result['derivation'],
        'raw_rate_SHA256_by_case': intake_result['raw_rate_SHA256_by_case'],
        'derived_rate_SHA256_by_case': intake_result['derived_rate_SHA256_by_case'],
        'source_inventory': intake_result['source_inventory'], 'snapshot_inventory': intake_result['snapshot_inventory'],
        'observed_derived_array': observed, 'original_snapshot_domain_passed': False,
        'no_80_counters_or_continuous_envelope': True})


def save_endpoint(prefix, context, index, endpoint):
    """Lossless exposed arrays first; malformed/nonfinite arrays are not hidden."""
    if context not in CONTEXTS or type(index) is not int or not 0 <= index < 80:
        raise ValueError('Registered context/owner required')
    observed = {}
    for kind, key in [('zero', '_zero_fluxes'), ('peak', '_capacity_fluxes')]:
        if key in endpoint:
            observed[kind] = save_array(prefix, f'{context}_{index}_{kind}.npy', endpoint[key])
    public = {k: v for k, v in endpoint.items() if not k.startswith('_')}
    eliminated = public.get('exact_fixed_zero_elimination')
    if isinstance(eliminated, dict):
        public['exact_fixed_zero_elimination'] = {k: {'count': len(ids),
            'ordered_IDs_SHA256': hashlib.sha256(body(ids)).hexdigest()} for k, ids in eliminated.items()}
    private_json(prefix, f'{context}_{index}.json', {'endpoint': public, 'observed_arrays': observed,
        'elimination_scope': 'Reconstruct eliminated IDs from common bounds and exact other79 task/drain zeros.'})


def validate_endpoint(endpoint, columns):
    return legacy().validate_endpoint(endpoint, columns)


def pure_endpoint(union, audits, index, scale, capacity):
    return legacy().pure_endpoint(union, audits, index, scale, capacity)


def build_union(native, references, build_rna_task, build_protein_task):
    union = native; audits = []
    for i, ref in enumerate(references):
        if ref['kind'] == 'RNA':
            union, audit = build_rna_task(union, ref['counts'], label='CYTO80_'+str(i), compartment='n')
            audit = {'translation_reaction': audit['polymerization_reaction'], **audit}
        else:
            union, audit = build_protein_task(union, ref['counts'], label='CYTO80_'+str(i))
        audits.append({'event': ref['event'], **audit})
        gc.collect()
    return union, audits


def admissions(certificate, rates, maximum):
    from vhcell.joint_resources import joint_flux_witness
    rates, maximum = np.asarray(rates, float), np.asarray(maximum, float)
    if (rates.shape != (6, 10, 80) or maximum.shape != (80,)
            or not np.isfinite(rates).all() or not np.isfinite(maximum).all()
            or np.any(rates < 0) or np.any(maximum < 0)
            or not np.array_equal(rates.max(axis=(0, 1)), maximum)):
        raise ValueError('Exact finite nonnegative sampled request maximum required')
    controls = [np.zeros(80), *[np.eye(80)[i]*maximum for i in range(80)],
                maximum, *rates.reshape(-1, 80)]
    reports = [joint_flux_witness(certificate, q, include_fluxes=False) for q in controls]
    good = [r for r in reports if r['admitted']]
    return {'passed': len(good) == 142, 'witnesses': len(reports),
        'sampled_maximum_weights': reports[81].get('endpoint_weights'),
        'zero_axis_control_indices': np.flatnonzero(maximum == 0).tolist(),
        'maximum_weight_sum': max((r['sum_endpoint_weights'] for r in good), default=0.),
        'maximum_balance_residual': max((r['maximum_balance_residual'] for r in good), default=0.),
        'maximum_incremental_per_event': max((max(r['incremental_balance_per_event']) for r in good), default=0.),
        'first_failure': next(({'index': i, 'report': r} for i, r in enumerate(reports) if not r['admitted']), None),
        'request_scope': 'Sixty retained snapshot requests and their componentwise sampled maximum; no continuous ceiling.'}


def resources(plan, extra=0, prelaunch=False):
    authenticate(plan)
    controller = load(ROOT/'scripts/launch_cytoplasmic_resources_v1.py', 'cytoplasmic_resource_budget_only')
    code = sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
    project = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    memory = next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    private = journal_usage(PRIVATE); rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if rss > LIMITS['RSS_bytes']:
        raise ValueError('Worker peak RSS cap')
    forecast = controller.budget_forecast(read(ROOT/POLICY), code=code+extra, project=project+extra,
        free=free-extra, memory=memory, private=private, prelaunch=prelaunch)
    return {'code_bytes': code+extra, 'project_bytes': project+extra, 'root_free_bytes': free-extra,
        'MemAvailable_bytes': memory, 'private_bytes': private, 'self_peak_RSS_bytes': rss, **forecast}


def write_project(path, value, plan):
    payload = body(value)
    if (str(path.relative_to(ROOT)) not in plan['phase_files']
            or len(payload) > plan['project_output_caps'][path.name]
            or sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())+len(payload) > plan['maximum_code_bytes']):
        raise ValueError('Registered complete-phase/output cap; private evidence retained')
    # Do not repeat a failed live resource guard while preserving its receipt.
    with path.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())


def run(protocol, expected):
    plan = read(protocol); require_plan(plan)
    if digest(protocol) != expected:
        raise ValueError('Frozen protocol hash changed')
    def guard(prelaunch=False):
        authenticate(plan)
        if digest(protocol) != expected:
            raise ValueError('Frozen protocol changed')
        for name, h in plan['approval_sha256'].items():
            if digest(ROOT/name) != h or read(ROOT/name).get('passed') is not True:
                raise ValueError('Passed approval changed')
        return resources(plan, prelaunch=prelaunch)
    before = guard(prelaunch=True); output = ROOT/RUN_DIRECTORY
    if any(p.exists() or p.is_symlink() for p in (output, PRIVATE)):
        raise ValueError('Fresh once-only worker/private paths required')
    os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (1800, 1800))
    output.mkdir(); started = time.monotonic()
    result = {'schema': 'cytoplasmic_resources_result_v1', 'passed': False, 'failure': None,
        'protocol_sha256': expected, 'contexts': {}, 'original_snapshot_domain_passed': False,
        'new_expression_or_counter_calls': 0, 'continuous_biological_envelope': False,
        'metabolic_feedback': False, 'experimental_validation': False,
        'source_cell_isoform_assigned': False, 'exact_capacity_optimality_claimed': False}
    try:
        selected = intake(plan); references = selected['references']
        budget = journal_budget(COLUMNS, os.statvfs(PRIVATE.parent).f_frsize)
        if os.getuid() != 1000 or PRIVATE.parent.is_symlink() or PRIVATE.parent.resolve() != PRIVATE.parent:
            raise ValueError('Owned persistent journal parent required')
        PRIVATE.mkdir(mode=0o700)
        save_demands(PRIVATE, selected, expected)
        private_json(PRIVATE, 'manifest.json', {'protocol_sha256': expected, 'journal_budget': budget,
            'event_order': [r['event'] for r in references], 'references': references,
            'columns': dict(zip(CONTEXTS, COLUMNS)), 'rows': dict(zip(CONTEXTS, ROWS)),
            'contract_sha256': plan['contract_sha256'], 'input_sha256': plan['input_sha256']})
        write_project(output/'manifest.json', {'protocol_sha256': expected, 'input_sha256': plan['input_sha256'],
            'approval_sha256': plan['approval_sha256'], 'contract_sha256': plan['contract_sha256'],
            'resources_before': before, 'signed_snapshot_sha256': FIXED_PINS[SNAPSHOT_SUMMARY],
            'signed_snapshot_passed': False, 'request_definition': plan['request_definition']}, plan)
        names = [r['event'] for r in references]
        result.update(zero_sampled_owners=[n for n, q in zip(names, selected['observed_max']) if q == 0],
            positive_sampled_owners=int(np.count_nonzero(selected['observed_max'] > 0)),
            derived_demand_sha256=digest(PRIVATE/'derived_demands_mol_s.npy'),
            derived_rate_SHA256_by_case=selected['derived_rate_SHA256_by_case'], derivation=selected['derivation'])
        # No production metabolic import/construction occurs before raw-derived
        # requests, proof and provenance have all been durably preserved.
        from cobra.util.array import create_stoichiometric_matrix
        from vhcell.biosynthesis import build_protein_task, capacity_endpoints
        from vhcell.rna_biosynthesis import build_rna_task
        from vhcell.joint_resources import prepare_joint_certificate
        loader = load(ROOT/'scripts/run_pten_coupling.py', 'accepted_human_contexts80')
        models, medium = loader.load_models()
        for c, context in enumerate(CONTEXTS):
            union, audits = build_union(models.pop(context), references, build_rna_task, build_protein_task)
            ids = [r.id for r in union.reactions]
            matrix = create_stoichiometric_matrix(union, array_type='lil').tocsr(); matrix.sort_indices()
            bounds = np.asarray([r.bounds for r in union.reactions], dtype='<f8')
            if matrix.shape != (ROWS[c], COLUMNS[c]):
                raise ValueError('Registered common operator shape changed')
            meta = {'shape': list(matrix.shape), 'audits': audits,
                'reaction_order_SHA256': hashlib.sha256(body(ids)).hexdigest(),
                'metabolite_order_SHA256': hashlib.sha256(body([m.id for m in union.metabolites])).hexdigest(),
                'bounds_f64_SHA256': hashlib.sha256(bounds.tobytes()).hexdigest(),
                'CSR_SHA256': hashlib.sha256(matrix.data.astype('<f8').tobytes()+
                    matrix.indices.astype('<u4').tobytes()+matrix.indptr.astype('<u4').tobytes()).hexdigest()}
            private_json(PRIVATE, context+'_audits.json', meta); endpoints = []
            for index, (ref, audit) in enumerate(zip(references, audits)):
                guard(); print('Solving registered80-owner endpoint:', context, ref['event'], flush=True)
                endpoint = pure_endpoint(union, audits, index, objective_scale(ref), capacity_endpoints)
                save_endpoint(PRIVATE, context, index, endpoint)
                validate_endpoint(endpoint, len(ids))
                if ids != [r.id for r in union.reactions] or not np.array_equal(bounds, np.asarray([r.bounds for r in union.reactions])):
                    raise ValueError('Temporary pure-axis bounds/order not restored')
                endpoints.append(endpoint); gc.collect()
            certificate = prepare_joint_certificate(endpoints, matrix, bounds)
            converted = np.asarray([[requests(row) for row in case] for case in selected['derived_rates']])
            report = admissions(certificate, converted, converted.max(axis=(0, 1)))
            result['contexts'][context] = {'capacities': [e['capacity'] for e in endpoints], **report}
            if not report['passed']:
                raise ValueError('A registered sampled request is outside the joint primal certificate')
            # Finish one context before expanding another; no solver/math change.
            del union, audits, endpoints, endpoint, certificate, matrix, bounds, meta
            gc.collect()
        result.update(passed=True, references=references,
            cost_vectors=legacy().ledger(references, np.zeros(80), names=names)['per_event'])
    except Exception as error:
        result['failure'] = {'type': type(error).__name__, 'message': str(error)}
    try:
        result['resources_after'] = guard(); result['all_pins_unchanged_after'] = True
    except Exception as error:
        result.update(passed=False, integrity_or_resource_failure=type(error).__name__+': '+str(error))
    try:
        result['private_journal'] = {'path': str(PRIVATE), 'inventory': journal_inventory(PRIVATE),
            'maximum_logical_or_allocated_bytes': journal_usage(PRIVATE)}
    except Exception as error:
        result.update(passed=False, private_inventory_failure=type(error).__name__+': '+str(error))
    result.update(elapsed_seconds=time.monotonic()-started,
        preservation_scope='Every exposed returned endpoint array before caller checks; arrays withheld internally by unchanged endpoint helper are unavailable. All derived requests retained; no duplicate basis/archive.')
    write_project(output/'summary.json', result, plan)
    print(json.dumps({'passed': result['passed'], 'failure': result['failure'], 'summary_sha256': digest(output/'summary.json')}), flush=True)
    return int(not result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    args = parser.parse_args(); raise SystemExit(run(args.run, args.sha256))
