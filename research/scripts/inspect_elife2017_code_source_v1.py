"""Read three registered MATLAB sources as text; never execute or extract them."""
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import stat
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/inspect_elife2017_code_source_v1.py'
TEST = 'tests/test_elife2017_code_source_v1.py'
PHASE = 'elife2017_code_source_audit_v1'
PLAN = 'models/elife2017_code_source_audit_v1.json'
PEER = 'results/elife2017_code_source_prelaunch_review_v1.json'
RESULT = 'results/elife2017_code_source_audit_v1.json'
FINDINGS = 'docs/ELIFE2017_CODE_SOURCE_FINDINGS_V1.md'
REVIEW = 'results/elife2017_code_source_review_v1.json'
CLOSURE = 'results/elife2017_code_source_preservation_v1.json'
FILES = (SELF, TEST, PLAN, PEER, RESULT, FINDINGS, REVIEW, CLOSURE)
OUTPUT_CAPS = {RESULT: 4096, FINDINGS: 6144, REVIEW: 1024, CLOSURE: 3072}
POLICY = 'results/resource_budget_phase_v107.json'
PARENT_RESULT = 'results/elife2017_code_archive_v1.json'
PARENT_REVIEW = 'results/elife2017_code_archive_saved_review_v1.json'
FIXED = {
    POLICY: 'd18a15911ef5f5a5e419b5ee9c592de6503906ab0ecad07ff8af9186d0fbf319',
    'models/elife2017_code_archive_v1.json': '96748174211428285968f8a7b197517a0a9daadaffa200a0fa2ecea6d6e960b6',
    PARENT_RESULT: '15830fa22c1d7526b223ae8858ea0eb165f22f68507f51f3c3fa19d4d5aad512',
    PARENT_REVIEW: 'ee34ca4de617d2906a4c5a6a284419c148df8c341acd82b9f93a859d02513ef0',
    'results/elife2017_code_archive_preservation_v1.json': '996a4d2bb443b57d010ebf1714d7fbaa70b103bd02df561aefe3c7f735c360db'}
INPUTS = (*FIXED, SELF, TEST)
CACHE = Path('/home/ubuntu/.cache/vhcell-elife2017-code-intake-v1')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def inspect_members(payload, expected):
    """Authenticate every selected body before strict UTF8 decoding in memory."""
    need(type(payload) is bytes and type(expected) is list and expected, 'Typed archive and selection')
    need(all(type(row['bytes']) is int and 0 < row['bytes'] <= 16384 for row in expected)
        and sum(row['bytes'] for row in expected) <= 32768, 'Source byte bounds')
    rows = []
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        need(archive.namelist() == [row['name'] for row in expected], 'Exact complete member selection')
        for selected in expected:
            member = archive.getinfo(selected['name'])
            need(not member.is_dir() and member.file_size == selected['bytes'], 'Registered member size')
            body = archive.read(member)  # ZipFile also checks the complete member CRC.
            need(len(body) == selected['bytes'] and sha(body) == selected['sha256'], 'Registered source hash')
            text = body.decode('utf-8')
            need('\x00' not in text, 'NUL is not MATLAB text')
            rows.append({**selected, 'line_count': len(text.splitlines()), 'text': text})
    return rows


def authenticate(plan):
    need(set(plan['input_sha256']) == set(INPUTS), 'Seven fixed inputs')
    for name, expected in plan['input_sha256'].items():
        path = ROOT/name
        need(not path.is_symlink() and path.resolve() == path and path.is_file()
            and sha(path.read_bytes()) == expected, 'Input changed: '+name)
    need(all(plan['input_sha256'][name] == expected for name, expected in FIXED.items()), 'Fixed parent identities')


def archive_bytes(expected):
    """Preserve the two retained files, including inventory bytes without parsing."""
    directory = CACHE.lstat()
    need(expected['path'] == str(CACHE) and CACHE.resolve() == CACHE and not CACHE.is_symlink()
        and stat.S_ISDIR(directory.st_mode) and directory.st_uid == 1000
        and stat.S_IMODE(directory.st_mode) == 0o700, 'Owned retained cache')
    need({p.name for p in CACHE.iterdir()} == set(expected['files']) == {'archive.zip', 'inventory.json'}, 'Two unchanged files')
    allocated = max(directory.st_size, directory.st_blocks*512)
    archive = None
    for name, record in expected['files'].items():
        path = CACHE/name; info = path.lstat()
        used = max(info.st_size, info.st_blocks*512); allocated += used
        need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == 1000
            and stat.S_IMODE(info.st_mode) == record['mode'] == 0o600
            and info.st_size == record['bytes'] <= 32768 and used == record['allocated_bytes'], 'Retained file metadata')
        body = path.read_bytes()
        need(sha(body) == record['sha256'], 'Retained bytes changed')
        if name == 'archive.zip': archive = body
    need(allocated == expected['allocated_bytes'] <= 65536, 'Retained allocation unchanged')
    return archive


def resources(prelaunch=False):
    policy = read(POLICY)
    present = {name: (ROOT/name).stat().st_size for name in FILES if (ROOT/name).is_file()}
    forecast = sum(present.values()) + sum(max(0, cap-present.get(name, 0)) for name, cap in OUTPUT_CAPS.items())
    need(forecast <= 32768 and all(present.get(name, 0) <= cap for name, cap in OUTPUT_CAPS.items()), 'Complete source-audit allowance')
    future = sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future += policy['reserved_future_output_bytes'] + sum(policy['new_private_caches'].values())
    memory = next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining'] < policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-future >= policy['minimum_filesystem_free_bytes']
        and memory >= (7516192768 if prelaunch else 6442450944)
        and usage.ru_maxrss*1024 <= 268435456 and usage.ru_utime+usage.ru_stime < 15, 'Resource envelope')


def finish_checks(report, check):
    """Run preservation checks after either outcome, keeping the first failure."""
    report['private_files_unchanged'] = False
    try:
        check()
        report['private_files_unchanged'] = True
    except Exception as error:
        report['passed'] = False
        report['final_check_failure'] = {'type': type(error).__name__, 'detail': str(error)[:100]}
        if report['failure'] is None: report['failure'] = report['final_check_failure']


def main(protocol_sha, peer_sha):
    started = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    def expired(*_): raise TimeoutError('SOURCE_AUDIT_WALL')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.001, started+30-time.monotonic()))
    need(sha((ROOT/PLAN).read_bytes()) == protocol_sha and sha((ROOT/PEER).read_bytes()) == peer_sha, 'Frozen protocol and peer')
    plan, peer = read(PLAN), read(PEER)
    need(plan['schema'] == PHASE and plan['status'] == 'FROZEN' and plan['phase_files'] == list(FILES)
        and plan['maximum_complete_bytes'] == 32768 and peer['passed'] is True
        and peer['protocol_sha256'] == protocol_sha, 'Registered read-only gate')
    authenticate(plan); resources(prelaunch=True)
    need(not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'Fresh result')
    policy, parent, reviewed = read(POLICY), read(PARENT_RESULT), read(PARENT_REVIEW)
    need(parent['passed'] is True and reviewed['passed'] is True and reviewed['source_stage_passed'] is True
        and reviewed['opaque_index_replayed'] is True and reviewed['result_sha256'] == FIXED[PARENT_RESULT], 'Accepted parent archive')
    selected = [{'name': row['name'], 'bytes': row['uncompressed_bytes'], 'sha256': row['uncompressed_sha256']}
        for row in parent['ZIP_index']['entries']]
    need(plan['members'] == selected and len(selected) == 3, 'All three registered MATLAB members')
    expected = policy['immutable_elife2017_code_cache']
    need(encoded(parent['private_journal']) == encoded(expected), 'Retained private binding')
    report = {'schema': PHASE+'_result', 'passed': False, 'failure': None,
        'protocol_sha256': protocol_sha, 'peer_sha256': peer_sha, 'input_sha256': plan['input_sha256'],
        'decoded_members': [], 'private_files_unchanged': False, 'archive_source_execution_calls': 0,
        'extracted_files': 0, 'HTTP_calls': 0, 'dataset_or_calibration_adoption': False}
    decoded = []
    try:
        payload = archive_bytes(expected)
        decoded = inspect_members(payload, selected)
        report['decoded_members'] = [{key: value for key, value in row.items() if key != 'text'} for row in decoded]
        report['passed'] = True
    except Exception as error:
        report.update(passed=False, failure={'type': type(error).__name__, 'detail': str(error)[:100]})
    def final_checks():
        authenticate(plan)
        archive_bytes(expected)  # Match the frozen baseline even after decoding fails.
        resources(); need(time.monotonic()-started < 30, 'Whole wall')
    finish_checks(report, final_checks)
    report['elapsed_seconds'] = time.monotonic()-started
    publication = encoded(report); need(len(publication) <= OUTPUT_CAPS[RESULT], 'Result cap')
    descriptor = os.open(ROOT/RESULT, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        need(stream.write(publication) == len(publication), 'Complete result'); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({'passed': report['passed'], 'result_sha256': sha(publication)}))
    if report['passed']:
        for row in decoded:
            print('\nSOURCE', row['name'], row['sha256'])
            for number, line in enumerate(row['text'].splitlines(), 1): print(f'{number}: {line}')
    return report['passed']


if __name__ == '__main__':
    need(len(sys.argv) == 3, 'Use PROTOCOL_SHA PEER_SHA')
    raise SystemExit(0 if main(*sys.argv[1:]) else 1)
