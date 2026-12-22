"""Acquire bounded version counterparts and the identified CK parameter file."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE_RECEIPT = 'results/ampk_rev1_source_acquisition_v1.json'
BASE_SHA = '0e186375c2579d0ec633c7953b4b2381e7dad79d11f66ef4243619f94d29272d'
HELPER = 'scripts/acquire_masspy_rbc_sources.py'
HELPER_SHA = '5bf136de607d83fd25245a9608b6444b87211673f8d528b2e05d1d2402428d90'
SELECTED = [
    ('fae0a55161ff3fffb74816ecf2fed7383e4e0e67', 'MM_nonessential_diffrax.py', 6647, '830cbc0321582aadefc0334ccf7a1313f5d179a1'),
    ('fae0a55161ff3fffb74816ecf2fed7383e4e0e67', 'MM_nonessential.json', 5799, '160bbb04ac23bc3442e333a503cb79d6249a6756'),
    ('fae0a55161ff3fffb74816ecf2fed7383e4e0e67', 'metabolism_diffrax.py', 1455, '6a0c0ae14840889ac2f6ff637b4d2dc98f74524f'),
    ('71513c063dee2e985c024099f44586be403dfc7d', 'metabolism_params_Coccimiglio.json', 853, 'aa73f794230ef6ef30f7d299a80d205fb49986eb'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    os.chdir(ROOT)
    assert sha(ROOT / BASE_RECEIPT) == BASE_SHA and sha(ROOT / HELPER) == HELPER_SHA
    base = json.loads((ROOT / BASE_RECEIPT).read_text())
    private = Path(base['private_directory'])
    for row in base['entries']:
        assert sha(row['private_path']) == row['sha256']
    # Reuse the same exact-body transport and resource checks, without
    # importing any acquired model/parameter source or invoking its functions.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('authenticated_blob_transport', ROOT / HELPER)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    spec = importlib.util.spec_from_file_location('ampk_acquisition_resource_checks', ROOT / 'scripts/acquire_ampk_source_v1.py')
    guards = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guards)
    before = guards.resources()
    assert base['network_response_body_bytes'] + sum(size + 1 for _, _, size, _ in SELECTED) <= 256 * 1024
    assert all(size <= 32768 for _, _, size, _ in SELECTED)
    output = ROOT / 'results/ampk_source_comparison_acquisition_v1.json'
    assert not output.exists()
    destination = private / 'source_comparison_v1'
    destination.mkdir(mode=0o700)
    entries = []
    for commit, filename, size, blob in SELECTED:
        guards.resources()
        source = 'src/ampk_models/models/' + filename
        url = 'https://raw.githubusercontent.com/natejlinden/AMPK/' + commit + '/' + source
        raw = transport.fetch_blob(url, size, blob)
        path = destination / (commit[:8] + '_' + filename)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
        entries.append({'commit': commit, 'source_path': source, 'private_path': str(path),
                        'url': url, 'bytes': size, 'git_blob_sha1': blob, 'sha256': sha(path), 'mode': oct(path.stat().st_mode & 0o777)})
    total = sum(p.stat().st_size for p in private.rglob('*') if p.is_file())
    assert total <= 2 * 1024**2
    for row in base['entries']:
        assert sha(row['private_path']) == row['sha256']
    receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
               'purpose': 'Actual version-mapping gap and missing eight CK constructor fields; no repairs or merged variants.',
               'base_acquisition_sha256': BASE_SHA, 'entries': entries,
               'additional_network_body_bytes': sum(row['bytes'] for row in entries),
               'aggregate_authorized_network_body_bytes': base['network_response_body_bytes'] + sum(row['bytes'] for row in entries),
               'maximum_network_body_bytes': 256 * 1024, 'private_total_bytes': total,
               'producer_sha256': sha(__file__), 'transport_sha256': HELPER_SHA,
               'resources_before': before, 'resources_after': guards.resources(),
               'model_function_or_model_package_or_native_calls': 0}
    raw = (json.dumps(receipt, indent=2, allow_nan=False) + '\n').encode()
    assert len(raw) < 8192
    with output.open('xb') as stream:
        stream.write(raw)
    print(json.dumps({'receipt': str(output.relative_to(ROOT)), 'sha256': sha(output),
                      'new_body_bytes': receipt['additional_network_body_bytes'], 'total_body_bytes': receipt['aggregate_authorized_network_body_bytes']}))


if __name__ == '__main__':
    main()
