"""Inspect ZIP metadata in memory without downloading genome member payloads."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

from vhcell.archive_window import ArchiveWindow


ROOT = Path(__file__).resolve().parents[1]
URL = 'https://zenodo.org/api/records/20496770/files/isosplicer_code_and_data.zip/content'
ARCHIVE_SIZE = 1146440929
DIRECTORY_OFFSET = 1136134023


def main():
    destination = ROOT/'results/isosplicer_archive_directory_v3.json'
    if destination.exists():
        raise FileExistsError(destination)
    phase = json.loads((ROOT/'results/resource_budget_phase_v3.json').read_text())
    project_bytes = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    if (project_bytes + 65536 + phase['reserved_future_output_bytes'] >= phase['maximum_project_path_visible_bytes']
            or shutil.disk_usage(ROOT).free - 65536 <= phase['minimum_filesystem_free_bytes']):
        raise RuntimeError('Metadata output/resource guard failed')
    length = ARCHIVE_SIZE-DIRECTORY_OFFSET
    if length > 12*1024**2:
        raise ValueError('Central-directory transfer exceeds12MiB')
    pins = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in [
        'scripts/inspect_isosplicer_directory.py', 'src/vhcell/archive_window.py',
        'tests/test_archive_window.py', 'results/resource_budget_phase_v3.json']}
    request = urllib.request.Request(URL, headers={
        'Range': f'bytes={DIRECTORY_OFFSET}-{ARCHIVE_SIZE-1}'})
    with urllib.request.urlopen(request, timeout=30) as response:
        if (response.status != 206 or response.headers.get('Content-Range')
                != f'bytes {DIRECTORY_OFFSET}-{ARCHIVE_SIZE-1}/{ARCHIVE_SIZE}'):
            raise ValueError('Exact directory range not honored; no payload read')
        directory = response.read(length+1)
    if len(directory) != length:
        raise ValueError('Directory-range size differs')
    # Absolute positions are essential for the original ZIP64 locator.
    window = ArchiveWindow(directory, offset=DIRECTORY_OFFSET, total_size=ARCHIVE_SIZE)
    with zipfile.ZipFile(window) as archive:
        entries = archive.infolist()
        selected = [{
            'name': item.filename, 'compressed_bytes': item.compress_size,
            'uncompressed_bytes': item.file_size, 'CRC32': f'{item.CRC:08x}',
            'compression': item.compress_type, 'original_local_header_offset': item.header_offset,
            'flag_bits': item.flag_bits,
        } for item in entries if item.filename.lower().endswith((
            '/isosplicer.py', '/hook.py', '/rungene.py', '/license',
            '/license.txt', '/license.md', '/copying', '/readme.md'))]
        count = len(entries)
    for name, expected in pins.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Inspector dependency changed during metadata access')
    record = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'CENTRAL_DIRECTORY_AND_END_RECORDS_ONLY_NO_MEMBER_PAYLOAD_ACCESS',
        'url': URL, 'range_start': DIRECTORY_OFFSET, 'range_end': ARCHIVE_SIZE-1,
        'network_bytes_this_attempt': len(directory), 'network_limit_this_attempt': 12*1024**2,
        'range_sha256_not_whole_archive': hashlib.sha256(directory).hexdigest(),
        'entry_count_parsed_with_ZIP64_support': count,
        'selected_code_or_terms_candidates': selected, 'input_sha256': pins,
        'archive_or_range_payload_retained': False, 'member_payloads_read': 0,
        'whole_archive_MD5_verified': False,
        'earlier_failed_rebased_directory_attempt_preserved': 'results/isosplicer_archive_directory_attempt_v2_failure.json',
        'license_scope': 'Zenodo metadata declaresCCBY4.0; archived source members have not yet been compared with GitHub blobs.',
    }
    encoded = (json.dumps(record, indent=2)+'\n').encode()
    if len(encoded) > 65536:
        raise ValueError('Compact metadata output limit exceeded')
    with destination.open('xb') as stream:
        stream.write(encoded)
    print(json.dumps({'receipt': str(destination), 'entries': count,
                      'candidate_names': [item['name'] for item in selected],
                      'output_bytes': len(encoded)}))


if __name__ == '__main__':
    main()
