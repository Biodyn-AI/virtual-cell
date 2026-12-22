#!/usr/bin/env python3
"""Record a solver-release metadata overlay and read-only reuse integrity."""
import base64
import csv
import email.parser
import hashlib
import importlib.metadata as distributions
import json
from pathlib import Path
import platform
import sys
import zipfile

from plan_ampk_cpu_runtime import MetadataNetwork, sha
from plan_lm_python_wheels import MetadataView, footer_fields
from vhcell.ampk_runtime_metadata import (
    check_closure, read_core_metadata, stage_footprint, summarize_directory,
)

ROOT = Path('/home/ubuntu/virtual-human-cell')
BASE = 'f33af6b28dff43ad82930053eeed04459180a6ecd7216f9857a2f54ace176e67'


def main():
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.tags import sys_tags
    from packaging.utils import canonicalize_name, parse_wheel_filename
    from tempfile import mkdtemp

    base_path = ROOT / 'results/ampk_cpu_runtime_metadata_v2.json'
    if sha(base_path.read_bytes()) != BASE:
        raise ValueError('Base candidate metadata receipt changed')
    base = json.loads(base_path.read_text())
    output = ROOT / 'results/ampk_cpu_runtime_solver_overlay_v1.json'
    if output.exists():
        raise ValueError('Fresh metadata overlay required')
    private = Path(mkdtemp(prefix='vhcell-ampk-solvermeta-', dir='/run/user/1000'))
    private.chmod(0o700)
    network = MetadataNetwork(private)
    rank = {tag: i for i, tag in enumerate(sys_tags())}
    environment = base['target_environment']
    packages = dict(base['packages'])
    overrides = {}
    for name, version in [('diffrax', '0.7.2'), ('optimistix', '0.1.0')]:
        release = json.loads(network.get(f'https://pypi.org/pypi/{name}/{version}/json', 512 * 1024))
        choices = []
        for item in release['urls']:
            if item['yanked'] or not item['filename'].endswith('.whl'):
                continue
            parsed_name, parsed_version, _, tags = parse_wheel_filename(item['filename'])
            ranks = [rank[tag] for tag in tags if tag in rank]
            if canonicalize_name(parsed_name) == name and str(parsed_version) == version and ranks:
                choices.append((min(ranks), item['filename'], item))
        if not choices:
            raise ValueError('No compatible candidate solver wheel')
        _, _, item = min(choices)
        url, size = item['url'], item['size']
        footer = network.get(url, 22, (size-22, size-1, size))
        start, length, _ = footer_fields(footer, size)
        directory = network.get(url, length, (start, start+length-1, size))
        with zipfile.ZipFile(MetadataView(size, [(start, directory), (size-22, footer)])) as archive:
            entries = archive.infolist()
        cores = [entry for entry in entries if entry.filename.endswith('.dist-info/METADATA')]
        if len(cores) != 1:
            raise ValueError('Exactly one solver core metadata member required')
        core = network.get(url + '.metadata', 128 * 1024)
        verified = read_core_metadata(core, cores[0], name, version)
        if not SpecifierSet(verified['requires_python']).contains(environment['python_full_version']):
            raise ValueError('Python incompatibility in solver overlay')
        record = {'version': version, 'mode': 'candidate_not_acquired',
            'filename': item['filename'], 'wheel_url': url,
            'publisher_sha256': item['digests']['sha256'],
            'full_wheel_sha256_not_yet_verified': True,
            'archive_bytes': size, **summarize_directory(entries),
            'directory_sha256': sha(directory), 'core_metadata_sha256': sha(core),
            'core_metadata_crc_size_verified': True,
            'requires_python': verified['requires_python'],
            'license_expression': verified['license_expression'],
            'license_summary': verified['license_summary'],
            'license_files_declared': verified['license_files_declared'],
            'active_requires': []}
        for raw in verified['requires']:
            requirement = Requirement(raw)
            if requirement.marker is None or requirement.marker.evaluate(environment):
                if requirement.extras:
                    raise ValueError('Active extra not admitted')
                record['active_requires'].append(raw)
        overrides[name] = record
        packages[name] = record
    edges = []
    for name, package in packages.items():
        for raw in package['active_requires']:
            requirement = Requirement(raw)
            edges.append((name, canonicalize_name(requirement.name), str(requirement.specifier)))
    check_closure(packages, edges)

    # License declarations and member identities are metadata only. Full notice
    # bodies remain unopened until any later reviewed, hash-verified stage.
    combined = base['network_records'] + network.records
    license_metadata = {}
    for name, package in packages.items():
        if package['mode'] != 'candidate_not_acquired':
            continue
        url = package['wheel_url']
        rows = [row for row in combined if row['url'] == url]
        footer_row = next(row for row in rows if row['bytes'] == 22)
        directory_row = next(row for row in rows if row['bytes'] != 22)
        core_row = next(row for row in combined if row['url'] == url + '.metadata')
        bodies = {}
        for key, row in [('footer', footer_row), ('directory', directory_row), ('core', core_row)]:
            body = Path(row['private_file']).read_bytes()
            if sha(body) != row['sha256'] or len(body) != row['bytes']:
                raise ValueError('Preserved metadata body changed')
            bodies[key] = body
        start, _, _ = footer_fields(bodies['footer'], package['archive_bytes'])
        with zipfile.ZipFile(MetadataView(package['archive_bytes'], [
                (start, bodies['directory']), (package['archive_bytes']-22, bodies['footer'])])) as archive:
            entries = archive.infolist()
        parsed = email.parser.BytesParser().parsebytes(bodies['core'])
        license_metadata[name] = {'declaration': str(parsed.get('License-Expression') or parsed.get('License') or '')[:256],
            'members': [{'name': entry.filename, 'bytes': entry.file_size,
                         'crc32': f'{entry.CRC:08x}'} for entry in entries
                        if entry.filename in package['license_paths'] and not entry.is_dir()]}

    reused = {}
    for name in ['numpy', 'scipy', 'typing-extensions']:
        distribution = distributions.distribution(name)
        path = Path(distribution._path)
        if (sha((path/'METADATA').read_bytes()) != packages[name]['metadata_sha256'] or
                sha((path/'RECORD').read_bytes()) != packages[name]['record_sha256']):
            raise ValueError('Read-only reuse metadata changed')
        count = total = 0
        aggregate = hashlib.sha256()
        unhashed = []
        for relative, encoded, expected_size in csv.reader((path/'RECORD').read_text().splitlines()):
            if not encoded:
                unhashed.append(relative)
                continue
            algorithm, expected = encoded.split('=', 1)
            if algorithm != 'sha256':
                raise ValueError('Only SHA256 installed RECORD files admitted')
            file = Path(distribution.locate_file(relative))
            digest = hashlib.sha256()
            size = 0
            with file.open('rb') as stream:
                while chunk := stream.read(65536):
                    size += len(chunk)
                    digest.update(chunk)
            if (base64.urlsafe_b64encode(digest.digest()).rstrip(b'=').decode() != expected
                    or size != int(expected_size)):
                raise ValueError('Read-only reuse content differs from RECORD: ' + relative)
            count += 1
            total += size
            if count > 20000 or total > 512 * 1024**2:
                raise ValueError('Read-only hash audit bounded scan exceeded')
            aggregate.update(relative.encode() + b'\0' + digest.digest())
        reused[name] = {'version': distribution.version, 'record_verified_files': count,
            'record_verified_bytes': total, 'ordered_path_sha256_aggregate': aggregate.hexdigest(),
            'unhashed_record_entries': unhashed,
            'license_declaration': str(distribution.metadata.get('License-Expression') or
                                       distribution.metadata.get('License') or '')[:256]}
    flags = next(line.split() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('flags'))
    receipt = {'schema': 'ampk_cpu_runtime_solver_overlay_v1',
        'base_receipt_sha256': BASE, 'overrides': overrides,
        'complete_active_edges': edges, 'license_metadata': license_metadata,
        'read_only_reuse_verification': reused,
        'host_glibc': platform.libc_ver(), 'host_avx': 'avx' in flags, 'host_avx2': 'avx2' in flags,
        'selected_versions': {name: package['version'] for name, package in packages.items()},
        'stage_footprint': stage_footprint(packages.values(), 8*1024**2, 128*1024**2),
        'network_records': network.records, 'metadata_network_bytes': network.bytes,
        'code_sha256': sha(Path(__file__).read_bytes()),
        'payload_or_runtime_import_or_model_call': False,
        'metadata_compatibility_passed': True,
        'reason': 'Primary Diffrax release notes identify compile/very-small-step fixes since0.7.0; no model outcomes inspected.'}
    body = (json.dumps(receipt, indent=2) + '\n').encode()
    if len(body) > 24 * 1024:
        raise ValueError('Compact overlay receipt cap')
    output.write_bytes(body)
    print(json.dumps({'passed': True, 'receipt': str(output), 'bytes': len(body),
        'sha256': sha(body), 'footprint': receipt['stage_footprint']}))


if __name__ == '__main__':
    main()
