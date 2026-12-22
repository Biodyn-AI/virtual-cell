"""Root-launched bounded static registry; never writes an SBML variant."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from vhcell.source_invariants import analyze_source

PHASE = 'source_invariant_registry_v1'
SOURCE = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
REGISTRY = 'results/expression_birth_registry_v1.json'
POLICY = 'results/resource_budget_phase_v43.json'
OUTPUT = 'results/source_invariant_registry_v1.json'
CODE = ('src/vhcell/source_invariants.py', 'tests/test_source_invariants.py',
    'scripts/audit_source_invariants_v1.py', 'docs/SOURCE_INVARIANT_REGISTRY.md')
FILES = (*CODE, OUTPUT)
OUTPUT_CAP = 20480
PHASE_CAP = 65536
FIXED = {SOURCE: 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    REGISTRY: '43f896582f635ab14984197958e3eb37720c135dd159210f98489181c0af36f4',
    POLICY: '074eb4592559df99b78a4a4537ba443f16a9ed81aef41d78332a2798f7b86a3a'}
ZERO_INDICES = (31, 44, 56, 57, 61, 62, 64, 67, 75, 76, 82, 113, 125, 129, 130, 134, 135, 141)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned_files():
    pins = {}
    for name in (*FIXED, *CODE):
        path = ROOT/name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise ValueError('Canonical regular source/software input required: '+name)
        pins[name] = digest(path)
    if any(pins[name] != checksum for name, checksum in FIXED.items()):
        raise ValueError('Fixed primary/registry/policy pin changed')
    return pins


def resources(pending=0):
    policy = json.loads((ROOT/POLICY).read_text())
    if digest(ROOT/POLICY) != FIXED[POLICY]:
        raise ValueError('Resource policy changed')
    code = sum((ROOT/name).stat().st_size for name in FILES if (ROOT/name).is_file())+pending
    forecast = sum((ROOT/name).stat().st_size for name in CODE)+OUTPUT_CAP
    if forecast > PHASE_CAP or code > PHASE_CAP or pending > OUTPUT_CAP:
        raise ValueError('Complete five-file phase/output forecast cap')
    own = policy['open_phases'][PHASE]
    if own['maximum_complete_project_bytes'] != PHASE_CAP:
        raise ValueError('Registered64KiB source phase required')
    other = sum(value['remaining_bytes'] for name, value in policy['open_phases'].items() if name != PHASE)
    future = PHASE_CAP-code+other+policy['reserved_future_output_bytes']
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+pending
    free = shutil.disk_usage(ROOT).free-pending
    # Reserve every newly registered private allowance conservatively. Do not
    # open, enumerate or credit the running V2 job's private outputs.
    private_reserve = sum(policy.get('new_private_caches', {}).values())
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    if (project+future >= policy['maximum_project_path_visible_bytes']
            or free-future-private_reserve < policy['minimum_filesystem_free_bytes']
            or memory < policy['minimum_MemAvailable_bytes']):
        raise ValueError('Global project/free/available-memory resource guard')
    return {'five_file_complete_forecast_bytes': forecast, 'phase_cap_bytes': PHASE_CAP,
        'actual_phase_bytes_plus_pending': code, 'project_bytes_plus_pending': project,
        'reserved_project_bytes': future, 'reserved_private_bytes_without_live_credit': private_reserve,
        'root_free_bytes_after_pending': free, 'MemAvailable_bytes': memory}


def production_contract(report):
    expected = {'source_species': 1196, 'stationary_promoter_pairs': 141,
        'constant_promoter_coordinates': 282, 'nonzero_balanced_gross_flow_pairs': 140,
        'zero_gross_flow_pairs': 1, 'zero_RNA_invariants': 18, 'zero_birth_columns': 36}
    if (report['counts'] != expected or tuple(report['zero_transcription_indices']) != ZERO_INDICES
            or tuple(row[0] for row in report['zero_RNA_rows']) != ZERO_INDICES
            or report['zero_initial_RNA_obstructions']
            or report['potential_native_coordinates_after_promoter_elimination'] != 914
            or report['potential_native_coordinates_after_additional_zero_RNAs'] != 896):
        raise ValueError('Exact141/18/1196 registered primary-source result required')
    for index, gene, compartment, pattern, on, off, clock in report['promoter_rows']:
        if on != 'k'+str(2438+index) or off != 'k'+str(2579+index):
            raise ValueError('Literal promoter parameter/index mapping changed')
    for row in report['zero_RNA_rows']:
        index = row[0]
        if (not row[-1] or not {'k'+str(2720+index)+'_1', 'k'+str(2720+index)+'_2'} <= set(row[-2])):
            raise ValueError('Both fixed-zero TC coefficients and regular-domain TL proof required')


def run(expected_script_sha256):
    if digest(Path(__file__)) != expected_script_sha256:
        raise ValueError('Externally reviewed audit script digest required')
    output = ROOT/OUTPUT
    if output.exists() or output.is_symlink():
        raise FileExistsError('Fresh once-only static output required')
    os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    before = pinned_files(); initial_resources = resources(); started = time.monotonic()
    report = {'schema': PHASE, 'passed': False}
    try:
        registry = json.loads((ROOT/REGISTRY).read_text())
        if (registry['passed_static_registry'] is not True or len(registry['rows']) != 141
                or registry['source_sha256'][SOURCE] != FIXED[SOURCE]):
            raise ValueError('Accepted141-row source registry required')
        genes = [row[registry['columns'].index('gene')] for row in registry['rows']]
        report = analyze_source((ROOT/SOURCE).read_bytes(), genes)
        production_contract(report)
    except Exception as error:
        report.update(passed=False, failure={'type': type(error).__name__, 'message': str(error)})
    after = pinned_files()
    if before != after:
        report.update(passed=False, failure={'type': 'IntegrityError', 'message': 'Input/software bytes changed during static audit'})
    report.update(input_sha256={name: before[name] for name in FIXED},
        software_sha256={name: before[name] for name in CODE}, all_pins_unchanged_before_after=before == after,
        source_registry_sha256=FIXED[REGISTRY], resource_policy_sha256=FIXED[POLICY],
        resources_before=initial_resources, elapsed_seconds=time.monotonic()-started,
        audit_method='ElementTree structure and Fraction coefficient/initializer arithmetic only; no engine, nativeRHS, birth-law snapshot, ODE, LP, HTTP or target access.',
        scope='Static exact-literal reduction candidate; no variant, source edit, new private cache, physical clock correction or bitwise C*V/V equivalence.')
    payload = (json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if len(payload) > OUTPUT_CAP:
        raise ValueError('Bounded compact registry output cap')
    resources(len(payload))
    with output.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({'passed': report['passed'], 'result_bytes': len(payload),
        'result_sha256': digest(output), 'complete_phase_bytes': sum((ROOT/name).stat().st_size for name in FILES)}))
    return int(not report['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true', required=True)
    parser.add_argument('--sha256', required=True)
    arguments = parser.parse_args()
    raise SystemExit(run(arguments.sha256))
