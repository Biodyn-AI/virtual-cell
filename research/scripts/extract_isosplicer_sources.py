"""Read only seven authenticated small ZIP source members using exact HTTP ranges.

This is source acquisition, not installation or simulation. The full archive,
genome, parameter workbooks and experiment/simulation outputs are never read.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import struct
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 128*1024
PINS = {
    'results/isosplicer_archive_directory_v3.json': 'aa2a4f81d3f2e67de6016b0703a2bea7f6797e6df9a680fbd811050aa30c8c3b',
    'results/isosplicer_github_metadata_v1.json': 'e876118bbcdd9ac72045d939d277ef1207c6a787caf61a00fc7fd8d8fc1afb1c',
    'results/isosplicer_zenodo_metadata_v1.json': 'd90bd5dbadeac42f948569c0f510f197f0ecda504a37871ac0b32efae71dec72',
    'results/resource_budget_phase_v3.json': '4c17daaab2bde877713bb6d3c6cb74ee755480bd6af045f8f6777f9b962fcfea',
}
SELECTED = {'model/hook.py', 'model/isosplicer.py', 'model/README.md', 'model/runGene.py',
            'publication_simulations/README.md', 'README.md', 'human_genome/README.md'}
PREFIX = 'isosplicer_code_and_data/Code/isosplicer/'


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def git_blob_sha1(content):
    return hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()


def fetch_range(url, start, end, total, *, opener=urllib.request.urlopen):
    if not (0 <= start <= end < total) or end-start+1 > LIMIT:
        raise ValueError('An explicitly bounded archive range is required')
    request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
    with opener(request, timeout=30) as response:
        if (response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{total}'
                or response.headers.get('Content-Encoding', 'identity') != 'identity'):
            raise ValueError('Exact identity-encoded HTTP range not honored; no body read')
        payload = response.read(end-start+2)
    if len(payload) != end-start+1:
        raise ValueError('HTTP range body differs from its exact requested length')
    return payload


def member_tail_size(header, entry):
    if len(header) != 30:
        raise ValueError('Exact thirty-byte local ZIP header required')
    signature, version, flags, method, _, _, crc, compressed, expanded, namesize, extrasize = struct.unpack('<4s5H3I2H', header)
    if (signature != b'PK\x03\x04' or version > 45 or flags != 0 or method not in (0, 8)
            or flags != entry['flag_bits'] or method != entry['compression']
            or f'{crc:08x}' != entry['CRC32'] or compressed != entry['compressed_bytes']
            or expanded != entry['uncompressed_bytes'] or not namesize
            or compressed > LIMIT or expanded > LIMIT):
        raise ValueError('Local ZIP header does not match supported central-directory metadata')
    length = namesize+extrasize+compressed
    if length > LIMIT:
        raise ValueError('Local filename/extra/compressed member range exceeds the bound')
    return length


def decode_member(header, tail, entry, git):
    if len(tail) != member_tail_size(header, entry):
        raise ValueError('Exact local filename/extra/compressed body required')
    namesize, extrasize = struct.unpack_from('<HH', header, 26)
    if tail[:namesize] != entry['name'].encode('utf-8'):
        raise ValueError('Local and central-directory member filenames differ')
    path = PurePosixPath(entry['name'])
    if path.is_absolute() or '..' in path.parts or '\\' in entry['name']:
        raise ValueError('Canonical relative member name required')
    compressed = tail[namesize+extrasize:]
    if entry['compression'] == 8:
        inflater = zlib.decompressobj(-15)
        try:
            content = inflater.decompress(compressed, entry['uncompressed_bytes']+1)
        except zlib.error as error:
            raise ValueError('Invalid deflate member') from error
        if not inflater.eof or inflater.unconsumed_tail or inflater.unused_data:
            raise ValueError('Complete bounded deflate stream without trailing bytes required')
    else:
        content = compressed
    if (len(content) != entry['uncompressed_bytes'] or len(content) != git['size']
            or f'{zlib.crc32(content):08x}' != entry['CRC32']
            or git_blob_sha1(content) != git['git_blob_sha1']):
        raise ValueError('Expanded size, central CRC or immutable Git blob identity differs')
    return content


def authenticate(pins):
    for name, expected in pins.items():
        if sha256((ROOT/name).read_bytes()) != expected:
            raise ValueError('Source acquisition input changed: '+name)


def resources():
    phase = json.loads((ROOT/'results/resource_budget_phase_v3.json').read_text())
    visible = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free = shutil.disk_usage(ROOT).free
    # This task retains <256KiB source+metadata, inside the phase reservation.
    if (visible+phase['reserved_future_output_bytes'] >= phase['maximum_project_path_visible_bytes']
            or free-256*1024 <= phase['minimum_filesystem_free_bytes']):
        raise ValueError('Source acquisition project/free-space guard failed')
    return {'project_path_visible_bytes': visible, 'filesystem_free_bytes': free}


def main():
    destination = ROOT/'artifacts/isosplicer_source_v1'
    receipt = ROOT/'results/isosplicer_source_acquisition_v1.json'
    if destination.exists() or receipt.exists():
        raise ValueError('Fresh acquisition paths required')
    pins = {**PINS, **{name: sha256((ROOT/name).read_bytes()) for name in
        ['scripts/extract_isosplicer_sources.py', 'tests/test_isosplicer_sources.py']}}
    authenticate(pins)
    before = resources()
    directory = json.loads((ROOT/'results/isosplicer_archive_directory_v3.json').read_text())
    zenodo = json.loads((ROOT/'results/isosplicer_zenodo_metadata_v1.json').read_text())
    github = json.loads((ROOT/'results/isosplicer_github_metadata_v1.json').read_text())
    entries = directory['selected_code_or_terms_candidates']
    relative = [entry['name'].removeprefix(PREFIX) for entry in entries]
    if len(entries) != 7 or set(relative) != SELECTED or any(not entry['name'].startswith(PREFIX) for entry in entries):
        raise ValueError('Only the seven authorized code/readme members may be accessed')
    if (sum(entry['uncompressed_bytes'] for entry in entries) > LIMIT
            or sum(entry['compressed_bytes'] for entry in entries) > LIMIT):
        raise ValueError('Aggregate compressed/expanded limits exceeded before access')
    blobs = {item['path']: item for item in github['tree'] if item['type'] == 'blob'}
    url = directory['url']; total = zenodo['files'][0]['size']
    if zenodo['files'][0]['links']['self'] != url or zenodo['metadata']['license']['id'] != 'cc-by-4.0':
        raise ValueError('Exact archive endpoint and declared deposit license required')
    fetched, records, transferred = [], [], 0
    for entry, name in zip(entries, relative):
        offset = entry['original_local_header_offset']
        if transferred+30 > LIMIT:
            raise ValueError('Aggregate transfer cannot accommodate another local header')
        header = fetch_range(url, offset, offset+29, total); transferred += len(header)
        tail_length = member_tail_size(header, entry)
        if transferred+tail_length > LIMIT:
            raise ValueError('Aggregate range transfer would exceed128KiB')
        tail = fetch_range(url, offset+30, offset+29+tail_length, total); transferred += len(tail)
        content = decode_member(header, tail, entry, blobs[name])
        fetched.append((name, content))
        records.append({'archive_metadata': entry, 'relative_source_path': name,
            'git_blob_sha1': blobs[name]['git_blob_sha1'], 'sha256': sha256(content),
            'local_header_range': [offset, offset+29], 'tail_range': [offset+30, offset+29+tail_length],
            'local_header_sha256': sha256(header), 'tail_sha256': sha256(tail),
            'local_header_central_CRC_and_Git_identity_verified': True})
    authenticate(pins)
    for name, content in fetched:
        path = destination/name; path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream: stream.write(content)
    record = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
        'input_sha256': pins, 'url': url, 'github_commit': github['commit'],
        'aggregate_HTTP_range_body_bytes': transferred, 'aggregate_compressed_member_bytes': sum(e['compressed_bytes'] for e in entries),
        'aggregate_expanded_source_bytes': sum(len(content) for _, content in fetched),
        'maximum_transfer_and_expansion_bytes_each': LIMIT, 'members': records,
        'deposit_license': zenodo['metadata']['license'], 'GitHub_reported_license': github['github_reported_license'],
        'license_scope': 'CC BY4.0 declares Code and Data for this deposit; all seven retained archive files match the pinned GitHub blobs exactly.',
        'publisher_whole_archive_MD5': zenodo['files'][0]['checksum'], 'whole_archive_MD5_verified': False,
        'central_directory_refetched': False, 'archive_or_compressed_members_retained': False,
        'genome_or_parameter_or_outcome_members_read': 0, 'installation_or_model_execution': False,
        'resources_before': before, 'resources_after': resources()}
    encoded = (json.dumps(record, indent=2, allow_nan=False)+'\n').encode()
    if len(encoded) > 32768: raise ValueError('Compact acquisition receipt limit exceeded')
    with receipt.open('xb') as stream: stream.write(encoded)
    print(json.dumps({'passed': True, 'receipt': str(receipt.relative_to(ROOT)),
        'receipt_sha256': sha256(encoded), 'transfer_bytes': transferred,
        'expanded_bytes': record['aggregate_expanded_source_bytes']}))


if __name__ == '__main__':
    main()
