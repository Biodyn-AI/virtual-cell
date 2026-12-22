"""Read OSF API and exact ZIP directories only; no response member is opened."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import struct
import sys
import tempfile
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vhcell.archive_window import ArchiveWindow

API = 'https://api.osf.io/v2/nodes/3xmub/files/osfstorage/?page%5Bsize%5D=100'
API_SHA256 = '28416cf2f0ccf03790cf6789b74fdeee4fdca09dc64203ef30a319475ff28015'


def footer_bounds(footer, total):
    """Support only a bounded, single-disk, uncommented ordinary ZIP directory."""
    if len(footer) != 22 or type(total) is not int or total <= 22:
        raise ValueError('Exact22-byte footer and positive archive size required')
    magic, disk, cd_disk, count_disk, count, size, offset, comment = struct.unpack('<4s4H2LH', footer)
    if (magic != b'PK\x05\x06' or disk or cd_disk or comment
            or count_disk != count or not 0 < count <= 512
            or not 0 < size <= 128*1024-22 or offset <= 0
            or offset + size != total - 22):
        raise ValueError('Unsupported/inconsistent ZIP footer; no response bytes requested')
    return offset, total - 1, count


def directory_metadata(body, offset, total, count):
    """The missing prefix makes response-member access impossible."""
    with zipfile.ZipFile(ArchiveWindow(body, offset=offset, total_size=total)) as archive:
        entries = archive.infolist()
        if len(entries) != count:
            raise ValueError('ZIP entry count differs from footer')
        return [{'name': entry.filename, 'compressed_bytes': entry.compress_size,
                 'uncompressed_bytes': entry.file_size, 'CRC32': f'{entry.CRC:08x}',
                 'header_offset': entry.header_offset, 'compression': entry.compress_type}
                for entry in entries]


def main():
    # Source records are local inputs, checked before private output creation.
    inputs = ['scripts/inspect_hillis_archive_metadata_v1.py', 'tests/test_hillis_archive_metadata.py',
              'scripts/extract_isosplicer_sources.py', 'src/vhcell/archive_window.py',
              'results/next_predictive_validation_metadata_v1.json', 'results/resource_budget_phase_v4.json']
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    input_sha = {name: sha(ROOT/name) for name in inputs}
    reserved = json.loads((ROOT / 'results/next_predictive_validation_metadata_v1.json').read_text())
    os.umask(0o077)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_AS, (256*1024**2,)*2)
    def expired(*_):
        raise TimeoutError('Metadata whole-wall bound')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(120)
    output = ROOT / 'results/hillis_archive_metadata_v2.json'
    if output.exists():
        raise ValueError('Fresh metadata receipt required; no automatic retry')
    private = Path(tempfile.mkdtemp(prefix='vhcell-hillis-metadata-', dir='/run/user/1000'))
    private.chmod(0o700)
    expected = {row['name']: row['bytes'] for row in reserved['OSF']['listed_unopened_files']}
    spec = importlib.util.spec_from_file_location('exact_range', ROOT / 'scripts/extract_isosplicer_sources.py')
    ranges = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ranges)
    used = 0
    def guard(anticipated=0):
        available = next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
        if used + anticipated > 2*1024**2 or available < 6*1024**3:
            raise RuntimeError('Metadata network/memory bound')
        if min(shutil.disk_usage(ROOT).free, shutil.disk_usage(private).free) < 1024**3:
            raise RuntimeError('Metadata filesystem floor')
        if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()) + 3*1024**2 + 131072 >= 1024**3:
            raise RuntimeError('Project/future metadata reserve')
        if sum(p.stat().st_size for p in private.rglob('*') if p.is_file()) + anticipated > 4*1024**2:
            raise RuntimeError('Private metadata cap')
    receipt = {'created_UTC': datetime.now(timezone.utc).isoformat(), 'passed': False,
               'scope': 'OSF API and exact ZIP central-directory metadata only; no local headers or outcome members requested/decoded, no model call or fitting.',
               'private_prefix': str(private), 'files': [],
               'input_SHA256': input_sha}
    try:
        guard(65536)
        with urlopen(Request(API, headers={'Accept-Encoding': 'identity'}), timeout=20) as response:
            if response.status != 200:
                raise ValueError('Successful OSF metadata response required')
            body = response.read(65537)
            if len(body) > 65536 or hashlib.sha256(body).hexdigest() != API_SHA256:
                raise ValueError('OSF metadata differs from inspected fixed inventory')
        used += len(body)
        (private / 'osf_file_metadata.json').write_bytes(body)
        data = json.loads(body)
        if data['links'].get('next') or {row['attributes']['name']: row['attributes']['size'] for row in data['data']} != expected:
            raise ValueError('Reserved eight-file cohort inventory changed')
        for row in data['data']:
            name, size, url = row['attributes']['name'], row['attributes']['size'], row['links']['download']
            item = {'name': name, 'archive_bytes': size, 'download_URL': url,
                    'publisher_declared_hashes': row['attributes']['extra']['hashes'],
                    'whole_archive_hash_verified': False, 'outcome_member_accesses': 0}
            receipt['files'].append(item)
            try:
                guard(22)
                footer = ranges.fetch_range(url, size-22, size-1, size)
                used += len(footer)
                (private / (name+'.footer')).write_bytes(footer)
                start, end, count = footer_bounds(footer, size)
                guard(end-start+1)
                directory = ranges.fetch_range(url, start, end, size)
                used += len(directory)
                (private / (name+'.directory')).write_bytes(directory)
                item.update(directory_range=[start, end], directory_SHA256=hashlib.sha256(directory).hexdigest(),
                            entries=directory_metadata(directory, start, size, count), directory_passed=True)
            except Exception as error:
                item.update(directory_passed=False, failure={'type': type(error).__name__, 'message': str(error)})
        receipt['passed'] = all(row['directory_passed'] for row in receipt['files'])
        receipt['API_SHA256'] = API_SHA256
    except Exception as error:
        receipt['failure'] = {'type': type(error).__name__, 'message': str(error)}
    finally:
        receipt['network_body_bytes'] = used
        receipt['outcome_member_accesses'] = 0
        encoded = (json.dumps(receipt, indent=2) + '\n').encode()
        if len(encoded) > 96*1024:
            raise RuntimeError('Compact metadata receipt cap')
        with output.open('xb') as stream:
            stream.write(encoded)
        signal.alarm(0)
    print(json.dumps({'passed': receipt['passed'], 'result_SHA256': sha(output), 'network_body_bytes': used,
                      'metadata': [{'name': x['name'], 'directory_passed': x.get('directory_passed'), 'entries': len(x.get('entries', []))} for x in receipt['files']]}))


if __name__ == '__main__':
    main()
