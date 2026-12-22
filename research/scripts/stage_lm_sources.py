#!/usr/bin/env python3
"""Receive only manifest-selected GitHub source bytes into fresh private RAM."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import resource
import shutil
import sys
import tempfile
import time

MAXIMUM = 16 * 1024**2
GIB = 1024**3


def validate_row(row):
    if not isinstance(row, list) or len(row) != 4: raise ValueError('Four-field source row required')
    path, size, sha, mode = row
    if not isinstance(path, str) or path.startswith('/') or '..' in PurePosixPath(path).parts or '\\' in path or '\0' in path or not path:
        raise ValueError('Unsafe source path')
    if type(size) is not int or not 0 <= size <= MAXIMUM or mode not in ['100644', '100755']:
        raise ValueError('Only bounded regular source blobs allowed')
    if not isinstance(sha, str) or len(sha) != 40 or any(x not in '0123456789abcdef' for x in sha):
        raise ValueError('Expected Git blob identity required')


def validate_rows(rows):
    expected = {}
    for row in rows:
        validate_row(row)
        if row[0] in expected: raise ValueError('Duplicate source manifest path')
        expected[row[0]] = row
    if sum(row[1] for row in rows) > MAXIMUM: raise ValueError('Selected source byte cap')
    return expected


def stage(record, expected, private, guard):
    path = record.get('path')
    if path not in expected: raise ValueError('Source was not selected in pinned manifest')
    row = expected[path]; validate_row(row)
    try: blob = base64.b64decode(''.join(record['content_base64'].split()), validate=True)
    except Exception as error: raise ValueError('Invalid encoded source') from error
    actual_git = hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest()
    if len(blob) != row[1] or actual_git != row[2]: raise ValueError('Exact source length/Git blob mismatch')
    guard(len(blob)); target = private / path
    if not target.resolve().is_relative_to(private.resolve()): raise ValueError('Source leaves private prefix')
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with target.open('xb') as handle: handle.write(blob)
    target.chmod(0o600)
    return {'path': path, 'bytes': len(blob), 'git_blob_SHA1': actual_git,
            'SHA256': hashlib.sha256(blob).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--manifest-sha', required=True)
    parser.add_argument('--receipt', required=True, type=Path)
    args = parser.parse_args()
    manifest_bytes = args.manifest.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != args.manifest_sha: raise ValueError('Source recipe changed')
    manifest = json.loads(manifest_bytes); expected = validate_rows(manifest['selected'])
    if args.receipt.exists(): raise ValueError('Fresh durable receipt required')
    runtime = Path('/run/user') / str(os.getuid())
    if runtime.stat().st_uid != os.getuid() or runtime.stat().st_mode & 0o077:
        raise ValueError('Private user runtime required')
    private = Path(tempfile.mkdtemp(prefix='vhcell-lm-source-', dir=runtime)); private.chmod(0o700)
    resource.setrlimit(resource.RLIMIT_AS, (256*1024**2, 256*1024**2))
    started = time.monotonic(); staged = []; failure = None
    root = args.receipt.resolve().parents[1]
    def guard(additional):
        mem = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if mem < 6*GIB or min(shutil.disk_usage(root).free, shutil.disk_usage(private).free)-additional < GIB:
            raise RuntimeError('RAM/root/tmpfs reserve failed')
        used = sum(p.stat().st_size for p in private.rglob('*') if p.is_file())
        if used+additional > MAXIMUM: raise RuntimeError('Private source-file cap')
        if time.monotonic()-started > 900: raise RuntimeError('Source relay wall cap')
    print(json.dumps({'ready': True, 'private_prefix': str(private), 'selected_files': len(expected),
                      'source_bytes': sum(x[1] for x in expected.values())}), flush=True)
    try:
        while True:
            line = sys.stdin.readline(1024**2)
            if not line: raise ValueError('Source relay ended before explicit completion')
            if len(line) >= 1024**2 or not line.endswith('\n'): raise ValueError('Source record length cap')
            record = json.loads(line)
            if record == {'finish': True}: break
            staged.append(stage(record, expected, private, guard))
            if len(staged) % 25 == 0: print(json.dumps({'staged_files': len(staged)}), flush=True)
        if len(staged) != len(expected): raise ValueError('Incomplete source closure')
        guard(65536)
    except Exception as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
    finally:
        validation = json.dumps(staged, sort_keys=True, separators=(',', ':')).encode()
        (private / 'source_validation.json').write_bytes(validation)
        receipt = {'complete': failure is None, 'failure': failure, 'private_prefix': str(private),
            'manifest_SHA256': args.manifest_sha, 'candidate_commit': manifest['candidate_commit'],
            'staged_files': len(staged), 'source_blob_bytes': sum(s['bytes'] for s in staged),
            'source_validation_SHA256': hashlib.sha256(validation).hexdigest(),
            'code_SHA256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'native_build_install_or_execution': False, 'wall_seconds': time.monotonic()-started}
        with args.receipt.open('x') as handle: json.dump(receipt, handle, indent=2)
        print(json.dumps(receipt), flush=True)
    if failure: raise SystemExit(1)


if __name__ == '__main__': main()
