#!/usr/bin/env python3
"""Plan an isolated LM Python closure from publisher metadata, not wheel bodies."""
import email.parser
import hashlib
import importlib.metadata as distributions
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import resource
import shutil
import stat
import struct
import sys
import tempfile
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zipfile
import zlib

ROOT = Path('/home/ubuntu/virtual-human-cell')
MAX_NETWORK = 8 * 1024**2
PRIOR_METADATA_BYTES = 81562 + 1195
VERSIONS = {'cython': '0.29.37', 'setuptools': '69.5.1', 'matplotlib': '3.9.4',
    'openpyxl': '3.1.5', 'tqdm': '4.67.1', 'contourpy': '1.3.3', 'cycler': '0.12.1',
    'fonttools': '4.60.1', 'kiwisolver': '1.4.9', 'pillow': '12.0.0',
    'pyparsing': '3.2.5', 'et-xmlfile': '2.0.0'}


def canonical(name): return re.sub('[-_.]+', '-', name).lower()
def sha(body): return hashlib.sha256(body).hexdigest()


def footer_fields(footer, size):
    if len(footer) != 22: raise ValueError('Exact comment-free ZIP footer required')
    signature, disk, cd_disk, disk_entries, entries, cd_size, cd_start, comment = struct.unpack('<4s4H2IH', footer)
    if (signature != b'PK\x05\x06' or disk or cd_disk or comment or entries != disk_entries
            or not 0 < entries < 20000 or entries == 65535
            or cd_start == 0xffffffff or cd_size == 0xffffffff
            or cd_size > 2*1024**2 or cd_start+cd_size != size-22):
        raise ValueError('Unsupported/invalid wheel ZIP footer')
    return cd_start, cd_size, entries


class MetadataView(io.RawIOBase):
    """A seekable view containing only footer/directory bytes, never payloads."""
    def __init__(self, size, ranges):
        super().__init__(); self.size = size; self.ranges = ranges; self.position = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        self.position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if self.position < 0: raise ValueError('Negative metadata seek')
        return self.position
    def read(self, size=-1):
        size = self.size-self.position if size < 0 else min(size, self.size-self.position)
        if size == 0: return b''
        for start, body in self.ranges:
            if start <= self.position and self.position+size <= start+len(body):
                result = body[self.position-start:self.position-start+size]; self.position += size
                return result
        raise ValueError('Attempted wheel member/payload read')


def directory_entries(footer, directory, size):
    start, length, count = footer_fields(footer, size)
    if length != len(directory): raise ValueError('Central directory length changed')
    view = MetadataView(size, [(start, directory), (size-22, footer)])
    with zipfile.ZipFile(view) as container: entries = container.infolist()
    if len(entries) != count: raise ValueError('Wheel entry-count mismatch')
    seen = set()
    for entry in entries:
        name = entry.filename
        if (name.startswith('/') or '..' in PurePosixPath(name).parts or '\\' in name
                or name in seen or entry.flag_bits & 1 or entry.compress_type not in [0, 8]
                or stat.S_IFMT(entry.external_attr >> 16) == stat.S_IFLNK):
            raise ValueError('Unsafe/nonregular wheel member metadata')
        seen.add(name)
    if sum(x.file_size for x in entries) > 256*1024**2: raise ValueError('Single-wheel expansion admission cap')
    return entries


def verify_core_metadata(body, entry, name, version):
    if len(body) != entry.file_size or zlib.crc32(body) & 0xffffffff != entry.CRC:
        raise ValueError('Publisher core metadata differs from wheel directory CRC/size')
    parsed = email.parser.BytesParser().parsebytes(body)
    if canonical(parsed['Name']) != canonical(name) or parsed['Version'] != version:
        raise ValueError('Exact selected distribution identity changed')
    return {'requires': parsed.get_all('Requires-Dist', []), 'requires_python': parsed.get('Requires-Python'),
            'license_expression': parsed.get('License-Expression'),
            'license_summary': (parsed.get('License') or '')[:256],
            'license_files_declared': parsed.get_all('License-File', [])}


def allowed_request(url, headers):
    parsed = urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname not in ['pypi.org', 'files.pythonhosted.org']:
        raise ValueError('Only official HTTPS package metadata endpoints allowed')
    if parsed.path.endswith('.whl') and not (headers or {}).get('Range'):
        raise ValueError('Whole wheel/package payload acquisition is forbidden')
    if parsed.hostname == 'files.pythonhosted.org' and not (parsed.path.endswith('.whl.metadata') or (headers or {}).get('Range')):
        raise ValueError('Only wheel directory ranges or core metadata permitted')


class Network:
    def __init__(self, private):
        self.private = private; self.bytes = PRIOR_METADATA_BYTES; self.records = []
    def guard(self, additional=0):
        memory = next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
        if memory < 6*1024**3 or min(shutil.disk_usage(self.private).free, shutil.disk_usage(ROOT).free)-additional < 1024**3:
            raise RuntimeError('Metadata RAM/filesystem reserve failed')
        if sum(p.stat().st_size for p in self.private.rglob('*') if p.is_file())+additional > MAX_NETWORK:
            raise RuntimeError('Private metadata file cap')
    def get(self, url, limit, headers=None, byte_range=None):
        allowed_request(url, headers); self.guard(limit)
        request = Request(url, headers={'User-Agent': 'vhcell-metadata-only-wheel-plan', **(headers or {})})
        with urlopen(request, timeout=20) as response:
            if response.url != url: raise ValueError('Metadata endpoint redirected unexpectedly')
            count = int(response.headers.get('Content-Length', '-1'))
            if not 0 <= count <= limit or self.bytes+count > MAX_NETWORK: raise RuntimeError('Exact metadata-body/network admission cap')
            if byte_range:
                start, end, total = byte_range
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{total}' or count != end-start+1:
                    raise ValueError('Exact metadata-only Content-Range required')
            elif response.status != 200: raise ValueError('Unexpected metadata HTTP status')
            chunks = []; remaining = count
            while remaining:
                self.guard(0); chunk = response.read(min(65536, remaining))
                if not chunk: raise ValueError('Truncated metadata response')
                chunks.append(chunk); remaining -= len(chunk); self.bytes += len(chunk)
            body = b''.join(chunks)
            path = self.private / ('HTTP_' + str(len(self.records)) + '.metadata')
            self.guard(len(body)); path.write_bytes(body)
            self.records.append({'url': url, 'body_bytes': len(body), 'SHA256': sha(body),
                'headers': dict(response.headers), 'private_file': path.name, 'byte_range': byte_range})
            return body
    def range(self, url, start, end, total):
        return self.get(url, end-start+1, {'Range': f'bytes={start}-{end}'}, (start, end, total))


def main():
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version
    output = ROOT / 'results/isosplicer_lm_python_dependencies_v1.json'
    if output.exists(): raise ValueError('Fresh Python dependency metadata receipt required')
    private = Path(tempfile.mkdtemp(prefix='vhcell-lm-pythonmeta-', dir='/run/user/'+str(os.getuid())))
    private.chmod(0o700); resource.setrlimit(resource.RLIMIT_AS, (256*1024**2, 256*1024**2))
    network = Network(private); tags = list(sys_tags()); rank = {tag:i for i, tag in enumerate(tags)}
    environment = {**default_environment(), 'extra': ''}
    available = {canonical(d.metadata['Name']): d for d in distributions.distributions() if d.metadata['Name']}
    h5py_path = ROOT/'artifacts/tools/hdf5_reader_v1/site-packages'
    for distribution in distributions.distributions(path=[str(h5py_path)]):
        available[canonical(distribution.metadata['Name'])] = distribution
    pending = ['numpy', 'pandas', 'scipy', 'h5py', 'cython', 'setuptools', 'matplotlib', 'openpyxl', 'tqdm']
    resolved = {}; edges = []; failure = None
    try:
        while pending:
            name = canonical(pending.pop(0))
            if name in resolved: continue
            if name in available and name not in VERSIONS:
                distribution = available[name]; metadata = distribution.metadata
                package_path = Path(distribution._path)
                record = {'name': name, 'version': distribution.version, 'source': 'existing_read_only_distribution',
                    'metadata_path': str(package_path), 'METADATA_SHA256': sha((package_path/'METADATA').read_bytes()),
                    'RECORD_SHA256': sha((package_path/'RECORD').read_bytes()) if (package_path/'RECORD').exists() else None,
                    'site_root': str(distribution.locate_file('')), 'new_archive_bytes': 0, 'new_expanded_bytes': 0}
                requires = distribution.requires or []
            else:
                if name not in VERSIONS: raise ValueError('Unregistered missing Python dependency: '+name)
                version = VERSIONS[name]; endpoint = f'https://pypi.org/pypi/{name}/{version}/json'
                release = json.loads(network.get(endpoint, 1024**2))
                choices = []
                for item in release['urls']:
                    if item['yanked'] or not item['filename'].endswith('.whl'): continue
                    parsed_name, parsed_version, _, wheel_tags = parse_wheel_filename(item['filename'])
                    compatible = [rank[tag] for tag in wheel_tags if tag in rank]
                    if canonical(parsed_name) != name or str(parsed_version) != version or not compatible: continue
                    if item.get('requires_python') and not SpecifierSet(item['requires_python']).contains(Version(environment['python_full_version'])): continue
                    choices.append((min(compatible), item['filename'], item))
                if not choices: raise ValueError('No publisher wheel matches exact Python/platform: '+name)
                _, _, item = min(choices, key=lambda x:(x[0], x[1])); size = item['size']; url = item['url']
                footer = network.range(url, size-22, size-1, size)
                start, length, count = footer_fields(footer, size)
                entries = directory_entries(footer, network.range(url, start, start+length-1, size), size)
                core = [entry for entry in entries if entry.filename.endswith('.dist-info/METADATA')]
                if len(core) != 1: raise ValueError('Exactly one wheel core metadata member required')
                meta_body = network.get(url+'.metadata', 128*1024)
                meta = verify_core_metadata(meta_body, core[0], name, version); requires = meta['requires']
                licenses = [entry.filename for entry in entries if any(word in PurePosixPath(entry.filename).name.lower() for word in ['license', 'copying', 'copyright', 'ofl'])]
                record = {'name': name, 'version': version, 'source': 'planned_official_PyPI_wheel_not_acquired',
                    'release_metadata_url': endpoint, 'filename': item['filename'], 'url': url,
                    'publisher_SHA256': item['digests']['sha256'], 'publisher_SHA_not_yet_payload_verified': True,
                    'new_archive_bytes': size, 'new_expanded_bytes': sum(entry.file_size for entry in entries),
                    'ZIP_entry_count': count, 'directory_metadata_SHA256': network.records[-2]['SHA256'],
                    'core_metadata_SHA256': sha(meta_body), 'core_metadata_matches_directory_CRC_and_size': True,
                    'license_expression': meta['license_expression'] or release['info'].get('license_expression'),
                    'license_summary': meta['license_summary'], 'license_files_declared': meta['license_files_declared'],
                    'license_paths_in_wheel': licenses, 'private_staging_root': '$PRIVATE/modules',
                    'pth_files_not_automatically_executed': [entry.filename for entry in entries if entry.filename.endswith('.pth')]}
            record['active_requires'] = []
            resolved[name] = record
            for raw in requires:
                requirement = Requirement(raw)
                if requirement.marker and not requirement.marker.evaluate(environment): continue
                dependency = canonical(requirement.name)
                if requirement.extras: raise ValueError('Unregistered dependency extras: '+raw)
                record['active_requires'].append(raw); edges.append([name, dependency, str(requirement.specifier)])
                pending.append(dependency)
        for owner, dependency, specifier in edges:
            if dependency not in resolved or not SpecifierSet(specifier).contains(Version(resolved[dependency]['version'])):
                raise ValueError('Unsatisfied exact active dependency: '+owner+' -> '+dependency+specifier)
        network.guard(0)
    except Exception as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
    journal = json.dumps(network.records, sort_keys=True, separators=(',', ':')).encode()
    (private/'HTTP_journal.json').write_bytes(journal)
    result = {'schema': 'vhcell.lm_python_metadata_closure.v1', 'complete': failure is None, 'failure': failure,
        'private_metadata_prefix': str(private), 'metadata_HTTP_body_bytes_including_prior_tree_commit': network.bytes,
        'metadata_HTTP_body_cap': MAX_NETWORK, 'prior_source_tree_commit_metadata_body_bytes': PRIOR_METADATA_BYTES,
        'response_headers_TLS_wire_bytes_not_in_body_counter': True, 'HTTP_journal_SHA256': sha(journal),
        'active_marker_environment': environment, 'packages': list(resolved.values()), 'active_edges': edges,
        'new_wheel_compressed_bytes': sum(x['new_archive_bytes'] for x in resolved.values()),
        'new_wheel_declared_expanded_bytes': sum(x['new_expanded_bytes'] for x in resolved.values()),
        'wheel_package_payload_bodies_acquired': 0, 'installation_build_or_new_package_import': False,
        'future_staging_policy': 'Empty private venv; flat modules on explicit PYTHONPATH (no automatic .pth processing); named read-only existing package links; do not run any setup.py/install/pip resolver.',
        'script_SHA256': sha(Path(__file__).read_bytes())}
    payload = json.dumps(result, indent=2)+'\n'
    if len(payload.encode()) > 45056: raise RuntimeError('Durable metadata receipt cap')
    with output.open('x') as handle: handle.write(payload)
    print(json.dumps({'receipt': str(output.relative_to(ROOT)), 'complete': failure is None,
        'SHA256': sha(payload.encode()), 'private_prefix': str(private), 'failure': failure,
        'new_wheel_compressed_bytes': result['new_wheel_compressed_bytes'],
        'new_wheel_declared_expanded_bytes': result['new_wheel_declared_expanded_bytes']}))
    if failure: raise SystemExit(1)


if __name__ == '__main__': main()
