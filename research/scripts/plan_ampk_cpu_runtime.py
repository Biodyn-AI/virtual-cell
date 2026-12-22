#!/usr/bin/env python3
"""Inspect candidate CPU wheel metadata; never acquire/import runtime payloads."""
import hashlib
import importlib.metadata as distributions
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from urllib.request import Request, urlopen
import zipfile

ROOT = Path('/home/ubuntu/virtual-human-cell')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vhcell.ampk_runtime_metadata import (
    assert_metadata_request, check_closure, stage_footprint, summarize_directory,
    read_core_metadata,
)
# These immutable helpers inspect ZIP metadata only. They do not import LM.
from plan_lm_python_wheels import MetadataView, footer_fields

VERSIONS = {'jax': '0.6.2', 'jaxlib': '0.6.2', 'equinox': '0.12.2',
    'diffrax': '0.7.0', 'lineax': '0.0.8', 'optimistix': '0.0.10',
    'jaxtyping': '0.3.2', 'ml-dtypes': '0.5.3', 'opt-einsum': '3.4.0',
    'wadler-lindig': '0.1.7'}
REUSE = {'numpy': '2.4.6', 'scipy': '1.17.1', 'typing-extensions': '4.16.0'}
NETWORK_LIMIT = 4 * 1024**2


def sha(body):
    return hashlib.sha256(body).hexdigest()


class MetadataNetwork:
    def __init__(self, private):
        self.private = private
        self.bytes = 0
        self.records = []
        self.cached = []
        previous = ROOT / 'results/ampk_cpu_runtime_metadata_v1.json'
        if previous.exists():
            if sha(previous.read_bytes()) != 'dae36c91092600eff51e3f35c69c63d6ca6c65f000dc5bd9c71dfb14e376d86e':
                raise ValueError('Preserved failed metadata receipt changed')
            self.cached = json.loads(previous.read_text())['network_records']

    def guard(self, additional=0):
        available = next(int(line.split()[1]) * 1024 for line in
            Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if (available < 6 * 1024**3 or
            min(shutil.disk_usage(ROOT).free, shutil.disk_usage(self.private).free) - additional < 1024**3):
            raise RuntimeError('RAM/filesystem free floor failed')
        if self.bytes + additional > NETWORK_LIMIT:
            raise RuntimeError('Metadata-only network cap failed')

    def get(self, url, limit, interval=None):
        assert_metadata_request(url, interval)
        self.guard(limit)
        for row in self.cached:
            if row['url'] == url and row['range'] == (list(interval) if interval else None):
                body = Path(row['private_file']).read_bytes()
                if len(body) != row['bytes'] or len(body) > limit or sha(body) != row['sha256']:
                    raise ValueError('Preserved metadata cache changed')
                self.records.append({**row, 'reused_from_failed_metadata_attempt': True})
                return body
        headers = {'Accept-Encoding': 'identity', 'User-Agent': 'vhcell-ampk-cpu-metadata'}
        if interval:
            headers['Range'] = f'bytes={interval[0]}-{interval[1]}'
        with urlopen(Request(url, headers=headers), timeout=20) as response:
            count = int(response.headers.get('Content-Length', '-1'))
            if response.url != url or not 0 <= count <= limit:
                raise ValueError('Metadata URL/length changed')
            if interval:
                start, end, total = interval
                if (response.status != 206 or count != end-start+1 or
                    response.headers.get('Content-Range') != f'bytes {start}-{end}/{total}'):
                    raise ValueError('Exact metadata-only Content-Range required')
            elif response.status != 200:
                raise ValueError('Metadata HTTP status changed')
            chunks = []
            remaining = count
            while remaining:
                self.guard(0)
                chunk = response.read(min(65536, remaining))
                if not chunk:
                    raise ValueError('Truncated metadata response')
                chunks.append(chunk)
                remaining -= len(chunk)
                self.bytes += len(chunk)
            body = b''.join(chunks)
            path = self.private / f'{len(self.records):03d}.metadata'
            with path.open('xb') as stream:
                stream.write(body)
            path.chmod(0o600)
            self.records.append({'url': url, 'bytes': count, 'sha256': sha(body),
                'range': interval, 'private_file': str(path)})
            return body


def main():
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.tags import sys_tags
    from packaging.utils import canonicalize_name, parse_wheel_filename
    from packaging.version import Version

    output = ROOT / 'results/ampk_cpu_runtime_metadata_v2.json'
    if output.exists():
        raise ValueError('Fresh metadata receipt required')
    private = Path(tempfile.mkdtemp(prefix='vhcell-ampk-cpumeta-', dir=f'/run/user/{os.getuid()}'))
    private.chmod(0o700)
    network = MetadataNetwork(private)
    environment = {**default_environment(), 'extra': ''}
    rank = {tag: i for i, tag in enumerate(sys_tags())}
    packages = {}
    edges = []
    pending = ['jax', 'equinox', 'diffrax']
    failure = None
    try:
        while pending:
            name = canonicalize_name(pending.pop(0))
            if name in packages:
                continue
            if name in REUSE:
                distribution = distributions.distribution(name)
                if distribution.version != REUSE[name]:
                    raise ValueError(f'Read-only reused distribution changed: {name}')
                path = Path(distribution._path)
                metadata = distribution.metadata
                requires = distribution.requires or []
                record = {'version': distribution.version, 'mode': 'existing_read_only',
                    'archive_bytes': 0, 'expanded_bytes': 0,
                    'dist_info': str(path), 'site_root': str(distribution.locate_file('')),
                    'metadata_sha256': sha((path / 'METADATA').read_bytes()),
                    'record_sha256': sha((path / 'RECORD').read_bytes()),
                    'license_expression': metadata.get('License-Expression'),
                    'license_classifiers': [x for x in metadata.get_all('Classifier', []) if x.startswith('License ::')],
                    'requires_python': metadata.get('Requires-Python')}
            else:
                if name not in VERSIONS:
                    raise ValueError(f'Unregistered default-extra dependency: {name}')
                version = VERSIONS[name]
                endpoint = f'https://pypi.org/pypi/{name}/{version}/json'
                release = json.loads(network.get(endpoint, 512 * 1024))
                choices = []
                for item in release['urls']:
                    if item['yanked'] or not item['filename'].endswith('.whl'):
                        continue
                    parsed_name, parsed_version, _, tags = parse_wheel_filename(item['filename'])
                    matching = [rank[tag] for tag in tags if tag in rank]
                    if canonicalize_name(parsed_name) != name or str(parsed_version) != version or not matching:
                        continue
                    if item.get('requires_python') and not SpecifierSet(item['requires_python']).contains(environment['python_full_version']):
                        continue
                    choices.append((min(matching), item['filename'], item))
                if not choices:
                    raise ValueError(f'No exact Python/platform wheel: {name}')
                _, _, item = min(choices, key=lambda row: (row[0], row[1]))
                url, size = item['url'], item['size']
                footer = network.get(url, 22, (size-22, size-1, size))
                start, length, count = footer_fields(footer, size)
                directory = network.get(url, length, (start, start+length-1, size))
                with zipfile.ZipFile(MetadataView(size, [(start, directory), (size-22, footer)])) as archive:
                    entries = archive.infolist()
                if len(entries) != count:
                    raise ValueError('Directory entry count changed')
                summary = summarize_directory(entries)
                cores = [entry for entry in entries if entry.filename.endswith('.dist-info/METADATA')]
                if len(cores) != 1:
                    raise ValueError('Exactly one core metadata entry required')
                core = network.get(url + '.metadata', 128 * 1024)
                verified = read_core_metadata(core, cores[0], name, version)
                requires = verified['requires']
                record = {'version': version, 'mode': 'candidate_not_acquired',
                    'filename': item['filename'], 'wheel_url': url,
                    'publisher_sha256': item['digests']['sha256'],
                    'full_wheel_sha256_not_yet_verified': True,
                    'archive_bytes': size, **summary,
                    'directory_sha256': sha(directory), 'core_metadata_sha256': sha(core),
                    'core_metadata_crc_size_verified': True,
                    'requires_python': verified['requires_python'],
                    'license_expression': verified['license_expression'] or release['info'].get('license_expression'),
                    'license_classifiers': [x for x in release['info'].get('classifiers', []) if x.startswith('License ::')],
                    'license_files_declared': verified['license_files_declared']}
            if record.get('requires_python') and not SpecifierSet(record['requires_python']).contains(environment['python_full_version']):
                raise ValueError(f'Unsupported Python requirement: {name}')
            record['active_requires'] = []
            packages[name] = record
            for raw in requires:
                requirement = Requirement(raw)
                if requirement.marker and not requirement.marker.evaluate(environment):
                    continue
                if requirement.extras:
                    raise ValueError('Unregistered active requirement extra')
                dependency = canonicalize_name(requirement.name)
                record['active_requires'].append(raw)
                edges.append((name, dependency, str(requirement.specifier)))
                pending.append(dependency)
        check_closure(packages, edges)
        footprint = stage_footprint(packages.values(), 8 * 1024**2, 128 * 1024**2)
        network.guard(0)
    except Exception as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
        footprint = None
    receipt = {'schema': 'ampk_cpu_runtime_metadata_v2',
        'registered_utc': datetime.now(timezone.utc).isoformat(),
        'candidate_not_historical_environment': True, 'payload_downloaded': False,
        'runtime_imported_or_installed': False, 'source_called': False,
        'target_environment': environment, 'private_metadata_prefix': str(private),
        'packages': packages, 'active_edges': edges, 'stage_footprint': footprint,
        'metadata_network_bytes': network.bytes, 'network_records': network.records,
        'input_code_sha256': {str(path.relative_to(ROOT)): sha(path.read_bytes()) for path in [
            Path(__file__), ROOT/'src/vhcell/ampk_runtime_metadata.py',
            ROOT/'tests/test_ampk_runtime_metadata.py', ROOT/'scripts/plan_lm_python_wheels.py']},
        'failure': failure, 'metadata_compatibility_passed': failure is None}
    body = (json.dumps(receipt, indent=2) + '\n').encode()
    if len(body) > 80 * 1024:
        raise ValueError('Compact durable metadata receipt cap')
    output.write_bytes(body)
    print(json.dumps({'passed': failure is None, 'failure': failure,
        'receipt': str(output), 'bytes': len(body), 'sha256': sha(body),
        'footprint': footprint, 'metadata_network_bytes': network.bytes}))
    return int(failure is not None)


if __name__ == '__main__':
    raise SystemExit(main())
