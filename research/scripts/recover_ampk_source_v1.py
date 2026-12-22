"""Recover six exact AMPK source/notice blobs; never import recovered files."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
COMMIT = '71513c063dee2e985c024099f44586be403dfc7d'
BASE = 'https://raw.githubusercontent.com/natejlinden/AMPK/' + COMMIT + '/'
CACHE_ROOT = Path('/home/ubuntu/.cache/vhcell-ampk-recovery-v1')
CACHE = CACHE_ROOT / 'source'
RECEIPTS = {
    'results/ampk_rev1_source_acquisition_v1.json': '0e186375c2579d0ec633c7953b4b2381e7dad79d11f66ef4243619f94d29272d',
    'results/ampk_source_comparison_acquisition_v1.json': '5eed03c0eebc9eb4f891f349adff7ab5723a2a176572c7f3021b1370e34c4247',
    'results/ampk_source_readiness_acquisition_v1.json': 'c97f179216b650288b6c297232d86f11e37ca2cf261f7dc3bafcec51c0df6871',
}
TRANSPORT = 'scripts/acquire_masspy_rbc_sources.py'
TRANSPORT_SHA = '5bf136de607d83fd25245a9608b6444b87211673f8d528b2e05d1d2402428d90'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_mapping(root):
    """Build the relocation map from immutable successful acquisition receipts."""
    loaded = {}
    for name, expected in RECEIPTS.items():
        if sha(root / name) != expected:
            raise ValueError('Original acquisition receipt changed: ' + name)
        loaded[name] = json.loads((root / name).read_text())
    base = loaded['results/ampk_rev1_source_acquisition_v1.json']['entries']
    comparison = loaded['results/ampk_source_comparison_acquisition_v1.json']['entries']
    readiness = loaded['results/ampk_source_readiness_acquisition_v1.json']['rows']
    selected = [
        ('model', next(row for row in base if row['source_path'].endswith('/MM_nonessential_diffrax.py'))),
        ('parameters', next(row for row in base if row['source_path'].endswith('/MM_nonessential.json'))),
        ('metabolism', next(row for row in comparison if row['commit'] == COMMIT)),
        ('utility', readiness[0]), ('caller', readiness[1]),
        ('license', next(row for row in base if row['source_path'] == 'LICENSE')),
    ]
    rows = []
    for role, record in selected:
        source = record.get('source_path', record.get('path'))
        commit = record.get('commit', record.get('ref', COMMIT))
        if commit != COMMIT:
            raise ValueError('Source branch mismatch')
        rows.append({'role': role, 'commit': commit, 'source_path': source,
                     'url': BASE + source, 'bytes': record['bytes'],
                     'sha256': record['sha256'],
                     'git_blob_sha1': record.get('git_blob_sha1', record.get('git')),
                     'original_private_path': record.get('private_path', record.get('private')),
                     'destination_relative': Path(source).name})
    if len({row['destination_relative'] for row in rows}) != len(rows):
        raise ValueError('Recovery destination collision')
    return rows


def require_authorized(plan):
    if plan.get('status') != 'FROZEN_ROOT_REVIEWED':
        raise ValueError('FROZEN_ROOT_REVIEWED source-only plan required')
    if plan.get('schema') != 'ampk_source_recovery_plan_v1':
        raise ValueError('Exact source recovery schema required')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Do not let urllib drain an unbudgeted redirect response body."""
    def http_error_302(self, request, response, status, message, headers):
        response.close()
        raise ValueError('Redirect responses are not authorized')
    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def verify_body(raw, row):
    blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if (len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']
            or blob != row['git_blob_sha1']):
        raise ValueError('Recovered body differs from exact original source')


def write_exclusive(path, raw):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(raw)


def private_parent(path):
    if path.is_symlink():
        raise ValueError('Persistent cache must not be a symlink')
    if not path.exists():
        os.mkdir(path, 0o700)
    if (not path.is_dir() or path.stat().st_uid != os.getuid()
            or path.stat().st_mode & 0o777 != 0o700):
        raise ValueError('Owned mode0700 persistent cache required')


def cache_usage(root):
    if root.is_symlink():
        raise ValueError('Persistent cache symlink rejected')
    cached = list(root.rglob('*')) if root.exists() else []
    if any(path.is_symlink() for path in cached):
        raise ValueError('Persistent cache symlink rejected')
    cache_bytes = sum(path.stat().st_size for path in cached if path.is_file())
    cache_allocated = sum(path.stat().st_blocks * 512 for path in cached)
    if root.exists():
        cache_allocated += root.stat().st_blocks * 512
    return cache_bytes, cache_allocated


def check_resources(visible, free, cache_bytes, cache_allocated, memory):
    # Preserve capacity for the ENTIRE separately charged recovery cache,
    # including its not-yet-acquired runtime, rather than only these sources.
    remaining = 512 * 1024**2 - cache_allocated
    if (visible + 3 * 1024**2 + 32768 >= 1024**3
            or free - remaining - 3 * 1024**2 <= 1024**3
            or max(cache_bytes, cache_allocated) + 2 * 1024**2 > 512 * 1024**2
            or memory < 6 * 1024**3):
        raise ValueError('Existing project/rootfs resource floor failed')


def resources():
    visible = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free = shutil.disk_usage(ROOT).free
    cache_bytes, cache_allocated = cache_usage(CACHE_ROOT)
    memory = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                  if line.startswith('MemAvailable:'))
    check_resources(visible, free, cache_bytes, cache_allocated, memory)
    return {'project_path_visible_bytes': visible, 'root_free_bytes': free,
            'persistent_cache_regular_bytes': cache_bytes,
            'persistent_cache_allocated_bytes': cache_allocated,
            'MemAvailable_bytes': memory}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    options = parser.parse_args()
    plan_path = Path(options.plan)
    if sha(plan_path) != options.plan_sha256:
        raise ValueError('Recovery plan digest mismatch')
    plan = json.loads(plan_path.read_text())
    require_authorized(plan)  # Reject drafts before directory/network activity.
    rows = source_mapping(ROOT)
    if (plan['sources'] != rows or plan['cache'] != str(CACHE)
            or plan['cache_root'] != str(CACHE_ROOT)):
        raise ValueError('Recovery relocation mapping changed')
    for name, expected in plan['input_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('Recovery input changed: ' + name)
    if sum(row['bytes'] + 1 for row in rows) > 256 * 1024:
        raise ValueError('Authorized response-body bound exceeded')
    output = ROOT / 'results/ampk_source_recovery_v1.json'
    failure = ROOT / 'results/ampk_source_recovery_v1_failure.json'
    if output.exists() or failure.exists() or CACHE.exists() or CACHE.is_symlink():
        raise ValueError('Fresh recovery prefix and receipt paths required')
    if (os.getuid() != 1000 or not CACHE_ROOT.parent.is_dir()
            or CACHE_ROOT.parent.is_symlink() or CACHE_ROOT.parent.stat().st_uid != os.getuid()):
        raise ValueError('Owned uid1000 .cache parent required')
    before = resources()
    if 0 not in os.sched_getaffinity(0):
        raise ValueError('Registered CPU0 unavailable')
    os.sched_setaffinity(0, {0})
    private_parent(CACHE_ROOT)
    os.mkdir(CACHE, 0o700)
    entries = []
    try:
        if sha(ROOT / TRANSPORT) != TRANSPORT_SHA:
            raise ValueError('Reviewed transport changed')
        spec = importlib.util.spec_from_file_location('exact_source_blob_transport', ROOT / TRANSPORT)
        transport = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(transport)
        opener = urllib.request.build_opener(NoRedirect()).open
        for row in rows:
            resources()
            raw = transport.fetch_blob(row['url'], row['bytes'], row['git_blob_sha1'], opener=opener)
            verify_body(raw, row)
            destination = CACHE / row['destination_relative']
            write_exclusive(destination, raw)
            entries.append(dict(row, recovered_path=str(destination), mode=oct(destination.stat().st_mode & 0o777)))
        if sum(path.stat().st_size for path in CACHE.rglob('*') if path.is_file()) != 95353:
            raise ValueError('Recovered private byte count changed')
        for row in entries:
            verify_body(Path(row['recovered_path']).read_bytes(), row)
        if sha(plan_path) != options.plan_sha256:
            raise ValueError('Recovery plan changed during acquisition')
        for name, expected in plan['input_sha256'].items():
            if sha(ROOT / name) != expected:
                raise ValueError('Recovery input changed during acquisition')
        receipt = {'passed': True, 'resources_after': resources()}
    except Exception as error:
        output = failure
        receipt = {'passed': False, 'error': type(error).__name__ + ': ' + str(error)}
    receipt.update({'schema': 'ampk_source_recovery_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'plan_sha256': options.plan_sha256, 'plan_path': str(plan_path),
        'cache': str(CACHE), 'entries': entries, 'resources_before': before,
        'successful_response_body_bytes': sum(row['bytes'] for row in entries),
        'planned_response_body_read_bound_bytes': sum(row['bytes'] + 1 for row in rows),
        'maximum_network_response_body_bytes': 256 * 1024,
        'maximum_private_source_bytes': 2 * 1024**2,
        'maximum_total_persistent_cache_bytes': 512 * 1024**2,
        'old_private_paths_recreated': False, 'old_receipts_changed': False,
        'source_imports_or_model_calls': 0, 'automatic_retry': False})
    body = (json.dumps(receipt, indent=2, allow_nan=False) + '\n').encode()
    if len(body) > 32768:
        raise ValueError('Compact recovery receipt cap exceeded')
    write_exclusive(output, body)
    print(json.dumps({'passed': receipt['passed'], 'receipt': str(output.relative_to(ROOT)),
                      'sha256': sha(output), 'cache': str(CACHE)}))
    if not receipt['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
