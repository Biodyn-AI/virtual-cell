"""Cold-restore the Colorado source bytes without decoding protein measurements."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time


def acquisition_manifest(root, entries):
    files = {}
    for entry in entries:
        rel = Path('physical', entry['culture'], entry['name'])
        if rel.is_absolute() or '..' in rel.parts or len(rel.parts) != 3 or str(rel) in files:
            raise ValueError('Invalid or duplicate registered acquisition path')
        path = root / rel
        sidecar = path.with_name(path.name + '.sha256')
        if not sidecar.is_file():
            return None
        raw = sidecar.read_bytes()
        checksum = raw.decode('ascii').strip()
        if not re.fullmatch('[a-f0-9]{64}', checksum) or path.stat().st_size != entry['bytes']:
            raise ValueError(f'Native acquisition metadata changed for {rel}')
        files[str(rel)] = checksum
        files[str(rel) + '.sha256'] = sha256(raw).hexdigest()
    return files


def recover(root, backup):
    sys.path.insert(0, str(backup))
    from create_recovery import digest, signer_fingerprint, verify_signed_receipt
    from preserve_published_manifest import preserve
    from repeat_turnover_16h_atlas115_colorado import physical_pairs
    from repeat_turnover_sparse_source import save_json

    registry = root / 'colorado_receiving_registry.json'
    entries = json.loads(registry.read_text())['files']
    cultures, pairs = physical_pairs(entries)
    if len(entries) != 120 or len(pairs) != 60:
        raise ValueError('Incomplete native site acquisition')
    while (files := acquisition_manifest(root, entries)) is None:
        time.sleep(20)
    for source in (registry, root / 'acquire_sources.py'):
        files[source.name] = digest(source)
    manifest = root / 'physical_release.sha256'
    manifest.write_text(''.join(f'{v}  {k}\n' for k, v in sorted(files.items())))
    checksum = digest(manifest)
    dest = backup / 'published_release_copies' / ('protein_f115_raw_' + checksum[:12])
    # The existing recovery helper clones each file and hashes the restored bytes.
    # A previous release may already exist, so also check its signed inventory
    # and every restored file directly before publishing the local pointer.
    preserve(root, dest, checksum, len(files), backup, manifest.name)
    verify_signed_receipt(dest, signer_fingerprint(backup / 'signing/recovery_ed25519.pub'))
    for name, expected in {**files, manifest.name: checksum}.items():
        if digest(dest / 'data' / name) != expected:
            raise ValueError(f'Cold-restored acquisition differs for {name}')
    report = dict(release=checksum, snapshot=str(dest), native_files=len(entries), physical_pairs=len(pairs),
        cultures=cultures, native_bytes=sum(r['bytes'] for r in entries), decoded_protein_outcomes=0)
    save_json(root / 'physical_restore.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    recover(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
