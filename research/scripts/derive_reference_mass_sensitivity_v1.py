"""Retrospective public-summary scaling; no model, arrays or observations.

This characterizes the stored approximate witness construction. It does not
estimate cell mass or prove that its sufficient threshold is a true minimum.
"""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil

ROOT = Path(__file__).resolve().parents[1]
POLICY = 'results/resource_budget_phase_v63.json'
RESULT = 'results/reference_mass_sensitivity_v1.json'
ENVELOPE = 'results/continuous_resource_envelope_v1.json'
CONE = 'results/source_invariant_cone_v1.json'
SAVED = 'code_history/review_reference_mass_sensitivity_saved_v1.py'
FILES = ('scripts/derive_reference_mass_sensitivity_v1.py', 'tests/test_reference_mass_sensitivity_v1.py',
    'docs/REFERENCE_MASS_SENSITIVITY_V1.md', SAVED, 'results/reference_mass_sensitivity_saved_review_v1.json',
    RESULT, 'results/reference_mass_sensitivity_preservation_v1.json')
FIXED = {
    POLICY: '8263660d66f1396b2693d4e749fd0d2f2c55929da48eafa4f8cdfef4ac181f44',
    'results/resource_budget_phase_v62.json': 'd782b38c239440d6eb6e3b5a89d0b79abce0e0102f590f4f4bc12d3356902f2b',
    ENVELOPE: '2d081903bc73d307710a556df6d57898c8189ced769183551b7c267e97a91a94',
    'results/continuous_resource_envelope_saved_review_v1.json': '1a38921dd72bdf94105cc543db6e91de21d196161c2f9b87d607ca84c1e40462',
    'results/continuous_resource_envelope_preservation_v1.json': '0e89674b9a0d9eb29d24988b2330b1a677b3faabfbdc98812cb713d4a60d30cb',
    CONE: '2edea823adebba8f64d8ffd913b6c2117321e6daafb9b3a5f501e411f9863830',
    'results/source_invariant_cone_saved_review_v1.json': '9a9983abe3a1bdfa8d430ce418cee3b95540d04ac3f9e3a02a8916679dbd05c4',
    'results/source_invariant_cone_preservation_v1.json': 'a46ea7746714b5fe395b11b9844b2a8f6b0c321221948c5bd72dbce524715bde',
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def fraction(value, *, positive=False):
    need(type(value) is F and (value > 0 if positive else value >= 0), 'Exact nonnegative fraction, or positive mass, required')
    return value


def threshold_mass_pg(rho, reference_mass_pg=F(100)):
    return fraction(rho)*fraction(reference_mass_pg, positive=True)


def scaled_rho(rho, mass_pg, reference_mass_pg=F(100)):
    return threshold_mass_pg(rho, reference_mass_pg)/fraction(mass_pg, positive=True)


def common_threshold(thresholds):
    need(isinstance(thresholds, (list, tuple)) and thresholds, 'Nonempty exact threshold list required')
    return max(fraction(value) for value in thresholds)


def upward_binary64(value):
    """Display the least finite binary64 upper bound; exact fractions decide gates."""
    fraction(value)
    try:
        upper = float(value)
    except OverflowError:
        raise ValueError('Finite threshold display required') from None
    need(math.isfinite(upper), 'Finite threshold display required')
    if F.from_float(upper) < value:
        upper = math.nextafter(upper, math.inf)
    need(math.isfinite(upper), 'Finite threshold display required')
    return upper


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def authenticate():
    pins = dict(FIXED)
    for name, checksum in pins.items():
        need(digest(ROOT/name) == checksum, 'Fixed parent bytes changed')
    for name in FILES[:4]:
        pins[name] = digest(ROOT/name)
    # Authenticate retained public evidence without opening any private journal.
    for base in ('continuous_resource_envelope', 'source_invariant_cone'):
        closure = read(ROOT/('results/'+base+'_preservation_v1.json'))
        result_path = 'results/'+base+'_v1.json'
        review_path = 'results/'+base+'_saved_review_v1.json'
        review = read(ROOT/review_path)
        need(closure['preservation_passed'] is True and closure['independent_replay_passed'] is True
            and review['passed'] is True and closure['result_sha256'] == FIXED[result_path] == review['result_sha256']
            and closure['saved_review_sha256'] == FIXED[review_path], 'Accepted parent bindings required')
        result = read(ROOT/result_path)
        for mapping in (result['input_sha256'], result['approval_sha256']):
            for name, checksum in mapping.items():
                need(name not in pins or pins[name] == checksum, 'Conflicting public parent pin')
                pins[name] = checksum
        for name, row in closure['entries'].items():
            need((ROOT/name).stat().st_size == row['bytes'], 'Retained public byte count changed')
            need(name not in pins or pins[name] == row['sha256'], 'Conflicting public pin')
            pins[name] = row['sha256']
    for name, checksum in pins.items():
        path = ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and path.resolve().is_relative_to(ROOT)
            and path.is_file() and not path.is_symlink() and digest(path) == checksum, 'Public pin changed: '+name)
    return pins


def resource_guard(pending=0, *, prelaunch=False):
    policy = read(ROOT/POLICY)
    spent = sum((ROOT/name).stat().st_size for name in FILES if (ROOT/name).is_file())+pending
    future = 65536-spent+policy['reserved_future_output_bytes']+sum(row['remaining_bytes']
        for name, row in policy['open_phases'].items() if name != 'reference_mass_sensitivity_v1')
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+pending
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                  if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(0 <= spent <= 65536 and project+future < policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-pending-future-sum(policy['new_private_caches'].values()) >= 1073741824
        and memory >= (7 if prelaunch else 6)*1073741824 and usage.ru_maxrss*1024 <= 268435456
        and usage.ru_utime+usage.ru_stime <= 30, 'Public phase/global resource reserve')


def derive():
    envelope, cone = read(ROOT/ENVELOPE), read(ROOT/CONE)
    need(envelope['passed'] is True and envelope['failure'] is None and cone['passed'] is True
        and cone['EIF4E_assumption_discharged_under_regular_continuation'] is True,
        'Accepted conditional envelope and entry-cone proof required')
    need(set(envelope['contexts']) == {'Human2_Ham_QC', 'MCF10A_REGP'}, 'Exact two stored contexts')
    contexts = {}
    thresholds = {}
    for name, row in sorted(envelope['contexts'].items()):
        certificate = row['certificate']
        need(certificate['passed'] is True and all(certificate['gates'].values())
            and certificate['direction_count'] == 162 and certificate['vertex_count'] == 163, 'All original witness gates required')
        rho = F(certificate['rho'])
        need(str(rho) == certificate['rho'] and rho <= 1, 'Canonical accepted reference weight sum')
        threshold = threshold_mass_pg(rho)
        thresholds[name] = threshold
        contexts[name] = {'rho_reference_sha256': hashlib.sha256(str(rho).encode()).hexdigest(),
            'threshold_mass_pg_exact': str(threshold), 'threshold_upper_binary64_pg': upward_binary64(threshold),
            'original_criteria_unchanged': certificate['criteria']}
    maximum = common_threshold(list(thresholds.values()))
    # Identify the exact maximizer without duplicating its several-kilobyte fraction.
    common_context = next(name for name, value in thresholds.items() if value == maximum)
    return {'schema': 'reference_mass_sensitivity_v1', 'analysis_kind': 'retrospective_public_analytic_characterization',
        'passed': True, 'reference_mass_pg_exact': '100', 'contexts': contexts,
        'common_threshold_context': common_context, 'common_threshold_upper_binary64_pg': upward_binary64(maximum),
        'sufficient_condition': 'm>0 and m>=the exact context threshold; both contexts require the common maximum.',
        'fixed_per_cell_birth_bounds': True, 'fixed_per_gDW_operators_bounds_and_maintenance': True,
        'same_uniform_approximate_witness_admission': True, 'regular_full_source_continuation_required': True,
        'incremental_residual_is_baseline_subtracted': True, 'total_residual_divided_by_request_scale_invariant': False,
        'exact_biochemical_feasibility_claimed': False, 'true_minimum_mass_proved': False,
        'physiological_mass_or_isoform_normalization_established': False,
        'machine_trajectory_or_global_existence_proved': False, 'new_private_bytes': 0,
        'new_model_array_LP_HTTP_or_observation_calls': 0}


def run(expected_producer):
    need(digest(Path(__file__)) == expected_producer, 'Root-sealed held producer required')
    output = ROOT/RESULT
    need(not output.exists() and not output.is_symlink(), 'Exclusive fresh public result required')
    os.umask(0o077)
    os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    pins = authenticate()
    resource_guard(prelaunch=True)
    direct = {name: pins[name] for name in (*FIXED, *FILES[:4])}
    report = {**derive(), 'input_sha256': direct, 'producer_sha256': expected_producer,
              'authenticated_public_pins': len(pins),
              'authenticated_public_manifest_sha256': hashlib.sha256(encoded(pins)).hexdigest(),
              'all_public_pins_unchanged_before_after': True}
    need(authenticate() == pins, 'Public inputs changed after derivation')
    payload = encoded(report)
    need(len(payload) <= 16384, '16KiB public result cap')
    resource_guard(len(payload))
    with output.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({'passed': True, 'result_sha256': digest(output), 'bytes': len(payload)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--producer-sha256', required=True)
    run(parser.parse_args().producer_sha256)
