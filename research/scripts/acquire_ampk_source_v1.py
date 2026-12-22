"""Acquire five authorized AMPK rev1 blobs into private RAM; no source import."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '71513c063dee2e985c024099f44586be403dfc7d'
BASE = 'https://raw.githubusercontent.com/natejlinden/AMPK/' + COMMIT + '/'
SELECTED = {
    'src/ampk_models/models/MM_nonessential.json': (6407, '41bd06d59c1a1c8161ad80f5b162d05ee133d32a'),
    'src/ampk_models/models/MM_nonessential_diffrax.py': (7452, 'b3bf6041048409f71d738b4a4e11e24579be2419'),
    'src/ampk_models/models/metabolism_diffrax.py': (1403, '5224a3024981cae6cbfc4d0dcc0a6708858ab77e'),
    'src/ampk_models/models/metabolism_params.json': (527, '9aa4e30be54f98c18b089666b2fa49546c7cff0e'),
    'LICENSE': (35149, 'f288702d2fa16d3cdf0035b15a9fcbc552cd88e7'),
}
HELPER = 'scripts/acquire_masspy_rbc_sources.py'
HELPER_SHA = '5bf136de607d83fd25245a9608b6444b87211673f8d528b2e05d1d2402428d90'
PHASE = 'results/resource_budget_phase_v4.json'
PHASE_SHA = 'ae60cddd74f01eff9e15a57dfd382d2a8f022bece7686d2fcb6264020f2c1e73'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resources():
    assert sha(ROOT / PHASE) == PHASE_SHA
    phase = json.loads((ROOT / PHASE).read_text())
    memory = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    values = {'project_path_visible_bytes': sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()),
              'root_filesystem_free_bytes': shutil.disk_usage(ROOT).free,
              'RAM_filesystem_free_bytes': shutil.disk_usage('/run/user/' + str(os.getuid())).free,
              'MemAvailable_bytes': memory}
    if (values['project_path_visible_bytes'] + phase['reserved_future_output_bytes'] + 65536 >= 1024**3
            or values['root_filesystem_free_bytes'] - 65536 <= 1024**3
            or values['RAM_filesystem_free_bytes'] - 2 * 1024**2 <= 1024**3
            or memory < 6 * 1024**3):
        raise ValueError('Existing project/free/memory resource floor failed')
    return values


def main():
    os.chdir(ROOT)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    output = ROOT / 'results/ampk_rev1_source_acquisition_v1.json'
    failure = ROOT / 'results/ampk_rev1_source_acquisition_v1_failure.json'
    if output.exists() or failure.exists():
        raise ValueError('Fresh receipt paths required; no automatic retry')
    assert sha(ROOT / HELPER) == HELPER_SHA
    before = resources()
    if sum(size + 1 for size, _ in SELECTED.values()) > 256 * 1024:
        raise ValueError('Authorized transfer cap exceeded')
    # Reuse the unchanged exact-length/Git-blob transport, whose seven fake
    # response tests pass. No acquired model or parameter file is imported.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('reviewed_exact_blob_transport', ROOT / HELPER)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    private = Path(tempfile.mkdtemp(prefix='vhcell-ampk-source-71513-', dir='/run/user/' + str(os.getuid())))
    os.chmod(private, 0o700)
    entries = []
    try:
        for name, (size, blob) in SELECTED.items():
            resources()
            raw = transport.fetch_blob(BASE + name, size, blob)
            path = private / Path(name).name
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(raw)
            entries.append({'source_path': name, 'private_path': str(path), 'url': BASE + name,
                            'bytes': size, 'git_blob_sha1': blob, 'sha256': sha(path), 'mode': oct(path.stat().st_mode & 0o777)})
        after = resources()
        assert sha(ROOT / HELPER) == HELPER_SHA
        total = sum(p.stat().st_size for p in private.rglob('*') if p.is_file())
        assert total <= 2 * 1024**2 and len(entries) == 5
        receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
                   'repository': 'natejlinden/AMPK', 'commit': COMMIT, 'entries': entries,
                   'network_response_body_bytes': sum(row['bytes'] for row in entries),
                   'maximum_network_body_bytes': 256 * 1024, 'private_directory': str(private),
                   'private_directory_mode': oct(private.stat().st_mode & 0o777), 'private_total_bytes': total,
                   'maximum_private_bytes': 2 * 1024**2, 'resources_before': before, 'resources_after': after,
                   'license': 'Exact full GPLv3 notice retained privately; publication/branch identity and unit/kinetic audit remain separate.',
                   'acquisition_source_sha256': sha(__file__), 'transport_source_sha256': HELPER_SHA,
                   'durable_model_source_copies': 0, 'source_function_or_model_package_or_native_calls': 0}
    except Exception as error:
        output = failure
        receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': False,
                   'error': type(error).__name__ + ': ' + str(error), 'entries_completed': entries,
                   'private_directory': str(private), 'automatic_retry': False, 'source_function_or_model_package_or_native_calls': 0}
    raw = (json.dumps(receipt, indent=2, allow_nan=False) + '\n').encode()
    assert len(raw) < 8192
    with output.open('xb') as stream:
        stream.write(raw)
    print(json.dumps({'passed': receipt['passed'], 'receipt': str(output.relative_to(ROOT)),
                      'sha256': sha(output), 'private_directory': str(private)}))
    if not receipt['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
