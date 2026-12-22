"""Locate native SRSF6 inputs in the ZIP directory; never open a member body."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

from vhcell.archive_window import ArchiveWindow

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    'results/isosplicer_archive_directory_v3.json': 'aa2a4f81d3f2e67de6016b0703a2bea7f6797e6df9a680fbd811050aa30c8c3b',
    'src/vhcell/archive_window.py': '52a5dbbe3968f94fab19dcd11ffaab9a6f531199ba85bc7fa7cac256f3a92e0d',
    'results/resource_budget_phase_v3.json': '4c17daaab2bde877713bb6d3c6cb74ee755480bd6af045f8f6777f9b962fcfea',
}


def select_members(entries):
    selected = []
    for item in entries:
        path = PurePosixPath(item.filename)
        if (path.name == 'SRSF6.xlsx' or path.name == 'isosplicer.yml'
                or (path.suffix == '.xlsx' and any(part.startswith('params_SRSF6_') for part in path.parts))):
            selected.append({'name': item.filename, 'compressed_bytes': item.compress_size,
                'uncompressed_bytes': item.file_size, 'CRC32': f'{item.CRC:08x}',
                'compression': item.compress_type, 'original_local_header_offset': item.header_offset,
                'flag_bits': item.flag_bits})
    return selected


def authenticate(pins):
    for name, expected in pins.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Fixture-directory input changed: '+name)


def main():
    destination = ROOT/'results/isosplicer_fixture_index_v1.json'
    if destination.exists(): raise FileExistsError(destination)
    pins = {**PINS, **{name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ['scripts/inspect_isosplicer_fixture_index.py', 'tests/test_isosplicer_fixture_index.py']}}
    authenticate(pins)
    phase = json.loads((ROOT/'results/resource_budget_phase_v3.json').read_text())
    visible = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    if (visible+phase['reserved_future_output_bytes'] >= phase['maximum_project_path_visible_bytes']
            or shutil.disk_usage(ROOT).free-65536 <= phase['minimum_filesystem_free_bytes']):
        raise ValueError('Fixture metadata project/free-space guard failed')
    previous = json.loads((ROOT/'results/isosplicer_archive_directory_v3.json').read_text())
    start, end = previous['range_start'], previous['range_end']
    length, total = end-start+1, end+1
    if length > 12*1024**2: raise ValueError('Directory-only network cap exceeded')
    request = urllib.request.Request(previous['url'], headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
    with urllib.request.urlopen(request, timeout=30) as response:
        if (response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{total}'
                or response.headers.get('Content-Encoding', 'identity') != 'identity'):
            raise ValueError('Exact directory range not honored; no payload read')
        content = response.read(length+1)
    if len(content) != length or hashlib.sha256(content).hexdigest() != previous['range_sha256_not_whole_archive']:
        raise ValueError('Exact authenticated directory body required')
    with zipfile.ZipFile(ArchiveWindow(content, offset=start, total_size=total)) as archive:
        entries = archive.infolist()
        if len(entries) != previous['entry_count_parsed_with_ZIP64_support']:
            raise ValueError('Directory entry count changed')
        selected = select_members(entries)
    authenticate(pins)
    record = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Directory-only native fixture discovery, no workbook/code/trajectory member payload read',
        'input_sha256': pins, 'url': previous['url'], 'range_start': start, 'range_end': end,
        'range_sha256_not_whole_archive': previous['range_sha256_not_whole_archive'],
        'network_bytes': length, 'maximum_directory_network_bytes': 12*1024**2,
        'entries_parsed': len(entries), 'selected_native_input_metadata': selected,
        'member_payloads_read': 0, 'directory_or_archive_payload_retained': False,
        'installation_or_model_execution': False, 'whole_archive_MD5_verified': False}
    encoded = (json.dumps(record, indent=2)+'\n').encode()
    if len(encoded) > 65536: raise ValueError('Compact selected-directory metadata limit exceeded')
    with destination.open('xb') as stream: stream.write(encoded)
    print(json.dumps({'receipt': str(destination.relative_to(ROOT)), 'receipt_sha256': hashlib.sha256(encoded).hexdigest(),
        'selected_entries': len(selected), 'gene_workbooks': [item['name'] for item in selected if PurePosixPath(item['name']).name == 'SRSF6.xlsx'],
        'network_bytes': length, 'retained_metadata_bytes': len(encoded)}))


if __name__ == '__main__': main()
