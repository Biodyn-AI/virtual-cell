#!/usr/bin/env python3
"""Inspect the official old CPU archive; never execute/import its contents."""
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.request import Request, urlopen

URL = 'https://luthey-schulten.chemistry.illinois.edu/lm/download/lm23/lm-2.3.0-linux-el7.tar.gz'
EXPECTED_BYTES = 27350091
PRIVATE_BYTES = 128 * 1024**2
PER_FILE_BYTES = 64 * 1024**2
PROCESS_BYTES = 256 * 1024**2
GIB = 1024**3
ROOT = Path('/home/ubuntu/virtual-human-cell')
RECEIPT = 'results/isosplicer_lm_cpu_prebuilt_inspection_v1.json'


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def validate_member(member):
    """Validate every name; links are only listed and never materialized."""
    name = member.name
    parts = PurePosixPath(name).parts
    if not name or name.startswith('/') or '\\' in name or '\0' in name or '..' in parts:
        raise ValueError('Unsafe tar member path')
    if member.size < 0 or member.size > PER_FILE_BYTES:
        raise ValueError('Tar individual-size cap')
    if member.sparse is not None or any('sparse' in x.lower() for x in member.pax_headers):
        raise ValueError('Sparse tar member unsupported')
    if member.isdir(): return 'directory_not_extracted'
    if member.issym() or member.islnk():
        target = member.linkname
        if not target or target.startswith('/') or '\\' in target or '\0' in target:
            raise ValueError('Unsafe tar link target')
        stack = list(parts[:-1]) if member.issym() else []
        for component in PurePosixPath(target).parts:
            if component == '..':
                if not stack: raise ValueError('Tar link escapes root')
                stack.pop()
            elif component != '.': stack.append(component)
        return 'symlink_not_extracted' if member.issym() else 'hardlink_not_extracted'
    if not member.isreg() or str(PurePosixPath(name)) == '.':
        raise ValueError('Only regular files/directories/link metadata supported')
    return 'regular'


def copy_exact(stream, output, expected, guard):
    """Bound download bytes, preserve a failed partial file and require EOF."""
    guard(expected)
    checksum = hashlib.sha256(); total = 0
    with Path(output).open('xb') as handle:
        while True:
            chunk = stream.read(min(1024**2, expected + 1 - total))
            if not chunk: break
            total += len(chunk)
            if total > expected: raise ValueError('Download exceeds exact publisher length')
            guard(len(chunk)); handle.write(chunk); checksum.update(chunk)
    if total != expected: raise ValueError('Download shorter than exact publisher length')
    return {'bytes': total, 'SHA256': checksum.hexdigest()}


class ExpandedReader:
    def __init__(self, source, maximum):
        self.source = source; self.maximum = maximum; self.total = 0

    def read(self, size=-1):
        count = min(size, self.maximum + 1 - self.total) if size >= 0 else self.maximum + 1 - self.total
        chunk = self.source.read(count)
        self.total += len(chunk)
        if self.total > self.maximum: raise ValueError('Expanded tar byte cap')
        return chunk


def scan_archive(archive, private, guard):
    """Stream tar; copy only selected regular ELF files to flat opaque names."""
    selected = []; licenses = []; count = 0; regular_bytes = 0; license_text_bytes = 0; seen = {}
    listing_path = private / 'tar_listing.jsonl'
    listing_hash = hashlib.sha256()
    with gzip.open(archive, 'rb') as compressed, listing_path.open('xb') as listing:
        reader = ExpandedReader(compressed, PRIVATE_BYTES)
        with tarfile.open(fileobj=reader, mode='r|') as container:
            for member in container:
                guard(0); count += 1
                if count > 20000: raise ValueError('Tar member-count cap')
                kind = validate_member(member)
                normalized = str(PurePosixPath(member.name))
                if normalized in seen and not (member.isdir() and seen[normalized] == 'directory_not_extracted'):
                    raise ValueError('Duplicate tar payload path')
                seen[normalized] = kind
                line = (json.dumps({'name': member.name, 'bytes': member.size, 'kind': kind,
                                    'linkname': member.linkname}, sort_keys=True) + '\n').encode()
                guard(len(line)); listing.write(line); listing_hash.update(line)
                if kind != 'regular': continue
                regular_bytes += member.size
                if regular_bytes > PRIVATE_BYTES: raise ValueError('Tar regular-file logical-size cap')
                basename = PurePosixPath(member.name).name
                native = basename in {'lm', 'lm_python'} or re.fullmatch(r'_?lm[^/]*\.so(?:\..*)?', basename)
                license_file = basename.lower() in {'license', 'license.txt', 'copying', 'copyright'}
                if not native and not license_file: continue
                handle = container.extractfile(member)
                if license_file:
                    record = {'archive_path': member.name, 'bytes': member.size, 'text_inspected': False}
                    if member.size <= 8192 and license_text_bytes + member.size <= 12288:
                        text = handle.read(); license_text_bytes += len(text)
                        record.update({'text_inspected': True, 'SHA256': hashlib.sha256(text).hexdigest(),
                                       'text': text.decode('utf-8', errors='replace')})
                    licenses.append(record); continue
                first = handle.read(4)
                if first != b'\x7fELF': continue
                target = private / ('selected_' + str(len(selected)) + '.elf')
                guard(member.size)
                with target.open('xb') as output:
                    output.write(first); remaining = member.size - 4
                    while remaining:
                        chunk = handle.read(min(1024**2, remaining))
                        if not chunk: raise ValueError('Truncated selected tar member')
                        guard(len(chunk)); output.write(chunk); remaining -= len(chunk)
                target.chmod(0o600)
                selected.append({'archive_path': member.name, 'bytes': member.size,
                                 'private_path': target.name, 'SHA256': digest(target)})
        # Verify gzip's remaining trailer/CRC even after tar end markers.
        while reader.read(65536): guard(0)
    return {'member_count': count, 'regular_logical_bytes': regular_bytes,
            'expanded_stream_bytes': reader.total, 'listing_SHA256': listing_hash.hexdigest(),
            'selected_ELF': selected, 'licenses': licenses}


def classify_metadata(dynamic, symbols, complete):
    needed = list(dict.fromkeys(re.findall(r'\(NEEDED\).*?\[([^\]]+)\]', dynamic)))
    initializers = sorted(set(re.findall(r'\b(?:PyInit_\w+|init_lm)\b', symbols)))
    compatibility = 'incompatible_python2_initializer' if 'init_lm' in initializers else 'unresolved'
    # A Python3 initializer alone does not establish Python3.11 ABI compatibility.
    return {'NEEDED': needed, 'Python_initializers': initializers,
            'Python3_11_compatibility': compatibility,
            'hook_symbol_observed': True if 'hookSimulation' in symbols else (False if complete else None),
            'count_view_symbol_observed': 'getSpeciesCountView' in symbols,
            'runSolver_symbol_observed': 'runSolver' in symbols,
            'absence_from_symbols_does_not_prove_API_absence': True}


def trusted_inspection(command, directory, guard):
    """Only system readelf/nm, clean loader environment; files cap all output."""
    executable = Path(command[0]).resolve()
    if command[0] not in ['/usr/bin/readelf', '/usr/bin/nm'] or executable.stat().st_uid != 0:
        raise ValueError('Only root-owned trusted ELF inspection tools allowed')
    guard(2 * 1024**2 + 4096); directory.mkdir(exist_ok=False)
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
        resource.setrlimit(resource.RLIMIT_AS, (PROCESS_BYTES, PROCESS_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))
    started = time.monotonic(); child = None
    with (directory / 'stdout').open('xb') as stdout, (directory / 'stderr').open('xb') as stderr:
        try:
            child = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'}, cwd=directory, preexec_fn=limits)
            while child.poll() is None:
                guard(0)
                if time.monotonic() - started > 10: raise TimeoutError('Trusted inspector wall cap')
                time.sleep(.05)
            returncode = child.wait()
        finally:
            if child is not None:
                if child.poll() is None: child.kill()
                child.wait()
    return {'command': command, 'tool_SHA256': digest(executable), 'returncode': returncode,
            'wall_seconds': time.monotonic() - started,
            'stdout_SHA256': digest(directory / 'stdout'), 'stderr_SHA256': digest(directory / 'stderr')}


def memory_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'): return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def main():
    started = time.monotonic(); receipt_path = ROOT / RECEIPT
    if receipt_path.exists(): raise ValueError('Fresh inspection receipt required; no duplicate acquisition')
    runtime = Path('/run/user') / str(os.getuid())
    if runtime.stat().st_uid != os.getuid() or runtime.stat().st_mode & 0o077:
        raise ValueError('Private user runtime directory required')
    if memory_available() < 6 * GIB + PROCESS_BYTES + PRIVATE_BYTES:
        raise RuntimeError('Initial memory reserve failed')
    private = Path(tempfile.mkdtemp(prefix='vhcell-lm-inspect-', dir=runtime)); private.chmod(0o700)
    resource.setrlimit(resource.RLIMIT_AS, (PROCESS_BYTES, PROCESS_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    if hasattr(os, 'sched_setaffinity'): os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    record = {'scope': 'Official old CPU archive metadata only; no engine execution/import/install',
        'url': URL, 'private_prefix': str(private), 'our_code_SHA256': digest(__file__),
        'publisher_checksum_supplied_for_this_inspection': False, 'acquisition_SHA_is_not_publisher_verified': True,
        'binary_or_module_execution': False, 'installation': False,
        'historical_isosplicer_backend_resolved': False,
        'limits': {'network_bytes': 32 * 1024**2, 'tmpfs_actual_files_bytes': PRIVATE_BYTES,
                   'process_address_space_bytes': PROCESS_BYTES, 'minimum_MemAvailable_bytes': 6 * GIB,
                   'minimum_root_and_tmpfs_free_bytes': GIB}, 'passed_metadata_inspection': False}
    def guard(additional):
        if time.monotonic() - started > 180: raise TimeoutError('Whole inspection wall cap')
        if memory_available() < 6 * GIB: raise RuntimeError('Available memory reserve failed')
        used = sum(p.stat().st_size for p in private.rglob('*') if p.is_file())
        if used + additional > PRIVATE_BYTES: raise RuntimeError('Private actual-file cap')
        if shutil.disk_usage(private).free - additional < GIB or shutil.disk_usage(ROOT).free < GIB:
            raise RuntimeError('Filesystem free reserve failed')
        project = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        if project + 65536 >= GIB: raise RuntimeError('Durable project cap')
    try:
        guard(EXPECTED_BYTES)
        request = Request(URL, headers={'User-Agent': 'vhcell-metadata-only-inspection'})
        with urlopen(request, timeout=30) as response:
            if response.url != URL or response.status != 200 or int(response.headers.get('Content-Length', '-1')) != EXPECTED_BYTES:
                raise ValueError('Official URL/status/exact publisher length changed')
            record['HTTP_headers'] = dict(response.headers)
            record['archive'] = copy_exact(response, private / 'official_cpu.tar.gz', EXPECTED_BYTES, guard)
        record['tar'] = scan_archive(private / 'official_cpu.tar.gz', private, guard)
        record['inspection'] = []
        for index, selected in enumerate(record['tar']['selected_ELF']):
            target = private / selected['private_path']; observations = {}
            for name, arguments in [('header', ['/usr/bin/readelf', '-h']), ('dynamic', ['/usr/bin/readelf', '-d']),
                                    ('symbols', ['/usr/bin/nm', '-D', '--defined-only'])]:
                directory = private / ('inspect_' + str(index) + '_' + name)
                result = trusted_inspection(arguments + [str(target)], directory, guard)
                observations[name] = result
            dynamic = (private / ('inspect_' + str(index) + '_dynamic') / 'stdout').read_text(errors='replace')
            symbols = (private / ('inspect_' + str(index) + '_symbols') / 'stdout').read_text(errors='replace')
            record['inspection'].append({'archive_path': selected['archive_path'], 'commands': observations,
                'ELF_header': (private / ('inspect_' + str(index) + '_header') / 'stdout').read_text(errors='replace')[:4096],
                'metadata': classify_metadata(dynamic, symbols, observations['symbols']['returncode'] == 0)})
        guard(0); record['passed_metadata_inspection'] = True
    except Exception as error:
        record['failure'] = {'type': type(error).__name__, 'message': str(error)}
    finally:
        if digest(__file__) != record['our_code_SHA256']:
            record['passed_metadata_inspection'] = False
            record['failure'] = {'type': 'IntegrityError', 'message': 'Inspection code changed during run'}
        record['wall_seconds'] = time.monotonic() - started
        record['private_actual_file_bytes'] = sum(p.stat().st_size for p in private.rglob('*') if p.is_file())
        record['private_file_SHA256'] = {str(p.relative_to(private)): digest(p) for p in private.rglob('*') if p.is_file()}
        record['final_MemAvailable_bytes'] = memory_available()
        payload = json.dumps(record, indent=2) + '\n'
        if len(payload.encode()) > 24576: raise RuntimeError('Durable receipt byte cap')
        with receipt_path.open('x') as handle: handle.write(payload)
        print(json.dumps({'receipt': RECEIPT, 'SHA256': digest(receipt_path), 'private_prefix': str(private),
                          'passed_metadata_inspection': record['passed_metadata_inspection']}))
    if not record['passed_metadata_inspection']: raise SystemExit(1)


if __name__ == '__main__': main()
