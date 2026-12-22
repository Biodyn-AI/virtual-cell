"""Once-only saved-array derivation; no source rates, native models or LPs."""
import argparse
import hashlib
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
from vhcell.all_birth_invariants import authenticated_proof, array_digest, derive_all_births

PHASE = 'all_birth_invariants_v1'
PRIVATE = Path('/home/ubuntu/.cache/vhcell-all-birth-invariants-v1')
SOURCE_PRIVATE = Path('/home/ubuntu/.cache/vhcell-expression-snapshot-v1')
PRIVATE_CAP = 1048576
PUBLIC_CAP = 16384
PHASE_CAP = 131072
METADATA_CAP = 65536
POLICY = 'results/resource_budget_phase_v45.json'
PROOF = 'results/source_invariant_registry_v1.json'
SNAPSHOT = 'runs/expression_snapshot_v1/summary.json'
PLAN = 'models/expression_snapshot_v2.json'
BIRTH_REGISTRY = 'results/expression_birth_registry_v1.json'
OUTPUT = 'results/all_birth_invariants_v1.json'
CODE = ('src/vhcell/all_birth_invariants.py', 'tests/test_all_birth_invariants.py',
    'scripts/derive_all_birth_invariants_v1.py', 'docs/ALL_BIRTH_INVARIANTS.md')
FILES = (*CODE, OUTPUT)
EXPECTED_SELECTED80_DATA_SHA256 = '7b8b68e7d7dd38a4bd350ccb88ecf87b07bcfbf1126f4e639e472b29fa498900'
FIXED = {POLICY: '4ec7c0ed3d80f3866c90d5e20490438e4c914642dc7ee7f2996f59f286c2cb1b',
    PROOF: '8400f1c4f5a5bb6c2ff5d5156c0a5311f7d6c482e264269e26404398b2886327',
    SNAPSHOT: 'b19461d1da2fdd6b35b6db70e0864e8e1aa86e67970f8a59ddcc3e5b1b69cac0',
    PLAN: 'c56a71966d5bfd2526d9dc0593d76e8b039786b8ab41fdaa5334d4c3c341fbc7',
    BIRTH_REGISTRY: '43f896582f635ab14984197958e3eb37720c135dd159210f98489181c0af36f4',
    'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml': 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    'results/expression_snapshot_saved_review_v1.json': '989788b8c2bc498c112ad8ef1229e45b67f9fe69e4617191865710c37a968f06',
    'results/expression_snapshot_preservation_v1.json': 'f90337ec2d2f95114f700d10eb3b3cffe2d0d3b88741e2a9120726c7cc5ddec1'}
OLD_PRIVATE_FILES = {'flags.npy', 'selected_mol_s.npy', 'metadata.json', 'rates_mol_s.npy'}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def body(value):
    return (json.dumps(value, separators=(',', ':'), allow_nan=False)+'\n').encode()


def read(path):
    return json.loads(Path(path).read_text())


def _input(name):
    path = ROOT/name
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
        raise ValueError('Canonical regular project input required: '+name)
    return path


def software_pins():
    return {name: digest(_input(name)) for name in CODE}


def _verify_map(pins):
    for name, checksum in pins.items():
        if digest(_input(name)) != checksum:
            raise ValueError('Changed source evidence: '+name)


def _merge(target, incoming):
    for name, checksum in incoming.items():
        if name in target and target[name] != checksum:
            raise ValueError('Conflicting accepted provenance pin: '+name)
        target[name] = checksum


def expected_events(registry):
    events = []; compartments = registry['compartments']
    for kind, prefix in [('RNA', 'vTC'), ('protein', 'vTL')]:
        for index, row in enumerate(registry['rows'], 1):
            fields = dict(zip(registry['columns'], row)); gene = fields['gene']
            if kind == 'protein' and fields['protein'] is None:
                continue
            events.append({'name': gene+'_'+kind, 'reaction': prefix+str(index), 'gene': gene,
                'product': 'm_'+gene if kind == 'RNA' else fields['protein'],
                'extent_compartment': compartments[fields['TC_extent_compartment' if kind == 'RNA' else 'TL_extent_compartment']]['id'],
                'product_compartment': compartments[fields['rna_compartment' if kind == 'RNA' else 'protein_compartment']]['id']})
    return events


def source_private_inventory(expected):
    if SOURCE_PRIVATE.is_symlink() or not SOURCE_PRIVATE.is_dir() or SOURCE_PRIVATE.resolve() != SOURCE_PRIVATE:
        raise ValueError('Original canonical snapshot private prefix required')
    stat = SOURCE_PRIVATE.stat()
    if stat.st_uid != 1000 or stat.st_mode & 0o777 != 0o700 or set(expected) != OLD_PRIVATE_FILES:
        raise ValueError('Original owned700 four-file snapshot required')
    entries = {}
    for path in SOURCE_PRIVATE.iterdir():
        s = path.lstat()
        if (path.name not in expected or path.is_symlink() or not path.is_file()
                or s.st_uid != 1000 or s.st_nlink != 1 or s.st_mode & 0o777 != 0o600
                or s.st_size != expected[path.name]['bytes'] or digest(path) != expected[path.name]['sha256']):
            raise ValueError('Original private file identity/pin changed')
        entries[path.name] = {'bytes': s.st_size, 'sha256': expected[path.name]['sha256']}
    if set(entries) != OLD_PRIVATE_FILES:
        raise ValueError('Every original snapshot artifact required')
    return entries


def authenticate_inputs():
    """Authenticate bytes/metadata only; array loading is a later explicit step."""
    _verify_map(FIXED); pins = dict(FIXED)
    proof_bytes = (ROOT/PROOF).read_bytes(); proof = authenticated_proof(proof_bytes)
    plan, summary = read(ROOT/PLAN), read(ROOT/SNAPSHOT)
    review = read(ROOT/'results/expression_snapshot_saved_review_v1.json')
    closure = read(ROOT/'results/expression_snapshot_preservation_v1.json')
    if (plan.get('status') != 'FROZEN' or plan.get('schema') != 'expression_snapshot_v1'
            or summary.get('schema') != 'expression_snapshot_result_v1' or summary.get('passed') is not False
            or summary.get('protocol_sha256') != FIXED[PLAN]
            or summary.get('accepted_eight_hashes_match') is not True
            or summary['assessment'].get('arithmetic_finite_gate') is not True
            or summary.get('arithmetic_error_count') != 0
            or review.get('passed') is not True or review.get('audited_snapshot_passed') is not False
            or review.get('all_rate_bits_equal') is not True or review.get('all_flag_bits_equal') is not True
            or closure.get('preservation_passed') is not True or closure.get('snapshot_domain_passed') is not False):
        raise ValueError('Accepted failed raw producer and independent replay must remain false/passed respectively')
    # These accepted producer maps are authenticated historical bytes, not an
    # instruction to execute their old controllers/resources or traverse DRAFTs.
    for mapping in (plan['input_sha256'], plan['approval_sha256'], proof['input_sha256'], proof['software_sha256']):
        _merge(pins, mapping)
    _verify_map(pins)
    for name in plan['approval_sha256']:
        if read(ROOT/name).get('passed') is not True:
            raise ValueError('Passed original producer approvals required')
    if summary['private_journal'].get('path') != str(SOURCE_PRIVATE):
        raise ValueError('Original snapshot prefix identity required')
    private = source_private_inventory(summary['private_journal']['files'])
    metadata = read(SOURCE_PRIVATE/'metadata.json'); contract = metadata['contract']
    if (metadata['protocol_sha256'] != FIXED[PLAN] or metadata['input_sha256'] != plan['input_sha256']
            or metadata['contract_sha256'] != summary['contract_sha256']
            or hashlib.sha256(body(contract)).hexdigest() != summary['contract_sha256']
            or contract['columns'] != expected_events(read(ROOT/BIRTH_REGISTRY))):
        raise ValueError('All278 event metadata differs from authenticated source registry')
    selected = contract['selected_columns']
    if (len(selected) != 80 or len(set(selected)) != 80
            or any(type(i) is not int or not 0 <= i < 278 for i in selected)):
        raise ValueError('Exact selected80 projection indices required')
    return {'pins': pins, 'proof_bytes': proof_bytes, 'private': private,
        'events': contract['columns'], 'selected_columns': selected,
        'conditions': metadata['conditions'], 'times': metadata['times']}


def selected_compatibility(derived, selected, substituted, events):
    overlap = sorted(set(selected) & set(substituted))
    # In the already accepted80 panel only ERBB4 belongs to the18-zero set.
    # Derive the two columns from the authenticated reaction order: TL27..30
    # are absent, so a transcription index is not a translation-column offset.
    lookup = {event['reaction']: i for i, event in enumerate(events)}
    if overlap != sorted([lookup['vTC61'], lookup['vTL61']]):
        raise ValueError('Selected80 zero-proof overlap differs from ERBB4-only source profile')
    projected = np.asarray(derived)[:, :, selected]
    checksum = array_digest(projected)
    if checksum != EXPECTED_SELECTED80_DATA_SHA256:
        raise ValueError('New view does not match the independently accepted ERBB4-only80 grid')
    return {'passed': True, 'selected80_array_sha256': checksum,
        'accepted_ERBB4_only_grid_sha256': EXPECTED_SELECTED80_DATA_SHA256,
        'zero_overlap_columns': overlap, 'data_hash_not_NPY_file_hash': True}


def create_private(prefix):
    prefix = Path(prefix)
    if prefix.parent.resolve() != prefix.parent or prefix.parent.stat().st_uid != os.getuid():
        raise ValueError('Owned canonical private parent required')
    prefix.mkdir(mode=0o700)


def private_inventory(prefix):
    prefix = Path(prefix)
    if prefix.is_symlink():
        raise ValueError('Private journal aliases forbidden')
    if not prefix.exists():
        return {'files': {}, 'logical_bytes': 0, 'allocated_bytes': 0}
    st = prefix.stat()
    if not prefix.is_dir() or st.st_uid != os.getuid() or st.st_mode & 0o777 != 0o700:
        raise ValueError('Owned private700 directory required')
    files = {}; logical = st.st_size; allocated = st.st_blocks*512
    for path in prefix.iterdir():
        s = path.lstat()
        if (path.name not in {'derived_births_mol_s.npy', 'provenance.json'} or path.is_symlink()
                or not path.is_file() or s.st_uid != os.getuid() or s.st_nlink != 1 or s.st_mode & 0o777 != 0o600):
            raise ValueError('Owned private regular600 artifacts required')
        files[path.name] = {'bytes': s.st_size, 'allocated_bytes': s.st_blocks*512, 'sha256': digest(path)}
        logical += s.st_size; allocated += s.st_blocks*512
    if max(logical, allocated) > PRIVATE_CAP:
        raise ValueError('Private logical/allocated1MiB cap')
    return {'files': files, 'logical_bytes': logical, 'allocated_bytes': allocated}


def private_write(prefix, name, payload):
    observed = private_inventory(prefix); block = os.statvfs(prefix).f_frsize
    if (name not in {'derived_births_mol_s.npy', 'provenance.json'}
            or name.endswith('.json') and len(payload) > METADATA_CAP
            or max(observed['logical_bytes']+len(payload)+block,
                observed['allocated_bytes']+((len(payload)+block-1)//block)*block+block) > PRIVATE_CAP):
        raise ValueError('Bounded private returned-artifact cap')
    with os.fdopen(os.open(Path(prefix)/name, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), 'wb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    return private_inventory(prefix)


def save_array(prefix, array):
    array = np.asarray(array)
    if array.dtype.kind not in 'biufc' or array.nbytes > PRIVATE_CAP:
        raise ValueError('Bounded non-object numeric return required')
    stream = io.BytesIO(); np.lib.format.write_array(stream, array, version=(1, 0), allow_pickle=False)
    return private_write(prefix, 'derived_births_mol_s.npy', stream.getvalue())


def resources(pending=0):
    if digest(ROOT/POLICY) != FIXED[POLICY]:
        raise ValueError('Current policy changed')
    policy = read(ROOT/POLICY)
    code = sum((ROOT/name).stat().st_size for name in FILES if (ROOT/name).is_file())+pending
    forecast = sum((ROOT/name).stat().st_size for name in CODE)+PUBLIC_CAP
    if code > PHASE_CAP or forecast > PHASE_CAP or pending > PUBLIC_CAP:
        raise ValueError('Complete five-file phase/output forecast cap')
    if policy['open_phases'][PHASE]['maximum_complete_project_bytes'] != PHASE_CAP:
        raise ValueError('Exact source phase allowance required')
    other = sum(value['remaining_bytes'] for name, value in policy['open_phases'].items() if name != PHASE)
    future = PHASE_CAP-code+other+policy['reserved_future_output_bytes']
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+pending
    free = shutil.disk_usage(ROOT).free-pending
    inventory = private_inventory(PRIVATE)
    private_reserve = sum(policy['new_private_caches'].values())-max(inventory['logical_bytes'], inventory['allocated_bytes'])
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if (project+future >= policy['maximum_project_path_visible_bytes']
            or free-future-private_reserve < policy['minimum_filesystem_free_bytes']
            or memory < policy['minimum_MemAvailable_bytes'] or peak > 268435456):
        raise ValueError('Global resource floors or bounded self RSS')
    return {'phase_bytes_plus_pending': code, 'five_file_complete_forecast_bytes': forecast,
        'project_bytes_plus_pending': project, 'root_free_bytes_after_pending': free,
        'reserved_project_bytes': future, 'reserved_private_bytes_without_other_live_credit': private_reserve,
        'MemAvailable_bytes': memory, 'self_peak_RSS_bytes': peak}


def run(expected_script_sha256):
    if digest(Path(__file__)) != expected_script_sha256:
        raise ValueError('Externally reviewed script digest required')
    output = ROOT/OUTPUT
    if any(path.exists() or path.is_symlink() for path in (output, PRIVATE)):
        raise FileExistsError('Fresh once-only derived-output paths required')
    os.umask(0o077); os.sched_setaffinity(0, {0}); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    code_before = software_pins(); before = resources(); started = time.monotonic()
    result = {'schema': PHASE, 'passed': False, 'raw_snapshot_audit_passed': False,
        'raw_snapshot_failure_reclassified': False, 'new_native_or_RHS_or_ODE_or_LP_or_HTTP_calls': 0}
    inputs = None; derivation = None; compatibility = None
    try:
        inputs = authenticate_inputs()
        raw = np.load(SOURCE_PRIVATE/'rates_mol_s.npy', allow_pickle=False)
        flags = np.load(SOURCE_PRIVATE/'flags.npy', allow_pickle=False)
        derived, derivation = derive_all_births(raw, flags, inputs['events'], inputs['proof_bytes'])
        create_private(PRIVATE); save_array(PRIVATE, derived)
        # Preserve the returned candidate before any cross-artifact comparison.
        compatibility = selected_compatibility(derived, inputs['selected_columns'],
            derivation['substituted_columns'], inputs['events'])
        private_write(PRIVATE, 'provenance.json', body({'schema': PHASE, 'derivation': derivation,
            'compatibility': compatibility, 'input_sha256': inputs['pins'], 'software_sha256': code_before,
            'source_private_artifacts': inputs['private'], 'source_private_path': str(SOURCE_PRIVATE),
            'conditions': inputs['conditions'], 'times': inputs['times'],
            'source_event_metadata_sha256': inputs['private']['metadata.json']['sha256'],
            'axis_order': ['condition', 'stored_time', 'literal_birth_event'], 'rate_unit': 'mol/s'}))
        result['passed'] = True
    except Exception as error:
        result['failure'] = {'type': type(error).__name__, 'message': str(error)}
    try:
        current = authenticate_inputs()
        if inputs is not None and (current['pins'] != inputs['pins'] or current['private'] != inputs['private']):
            raise ValueError('Original evidence changed during saved derivation')
        if software_pins() != code_before:
            raise ValueError('Held software changed during derivation')
        result.update(all_source_private_and_software_pins_unchanged=True, resources_after=resources())
    except Exception as error:
        result.update(passed=False, integrity_or_resource_failure=type(error).__name__+': '+str(error))
    try:
        inventory = private_inventory(PRIVATE)
    except Exception as error:
        result.update(passed=False, private_inventory_failure=type(error).__name__+': '+str(error))
        inventory = {'inventory_verified': False}
    result.update(derivation=derivation, selected80_compatibility=compatibility,
        fixed_input_sha256=FIXED, software_sha256=code_before, resources_before=before,
        source_private_path=str(SOURCE_PRIVATE), source_private_artifacts=inputs['private'] if inputs else {},
        private_journal={'path': str(PRIVATE), **inventory},
        elapsed_seconds=time.monotonic()-started,
        scope='Saved invariant demand view only; original failed producer/flags/states unchanged, no current V2 private access or input replacement, no full-network positivity or physical calibration.')
    payload = body(result)
    # A repeated failing live floor must not suppress a bounded failure receipt.
    if result['passed']:
        try:
            resources(len(payload))
        except Exception as error:
            result.update(passed=False, final_resource_failure=type(error).__name__+': '+str(error))
            payload = body(result)
    if len(payload) > PUBLIC_CAP or sum((ROOT/name).stat().st_size for name in FILES if (ROOT/name).is_file())+len(payload) > PHASE_CAP:
        raise ValueError('Bounded final receipt; private candidate preserved')
    with output.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({'passed': result['passed'], 'result_sha256': digest(output), 'result_bytes': len(payload)}))
    return int(not result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true', required=True)
    parser.add_argument('--sha256', required=True); arguments = parser.parse_args()
    raise SystemExit(run(arguments.sha256))
