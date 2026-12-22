"""First physical text records and DOCX ZIP index only; no data-table reader."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import resource
import shutil
import stat
import struct
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'mcf10a_processed_source_structure_v1'
RESULT = 'results/mcf10a_processed_source_structure_v1.json'
POLICY = 'results/resource_budget_phase_v60.json'
PRIVATE = Path('/home/ubuntu/.cache/vhcell-mcf10a-processed-sources-v1')
SOURCE_PLAN = 'models/mcf10a_processed_source_access_v1.json'
SOURCE_RESULT = 'results/mcf10a_processed_source_access_v1.json'
SOURCE_REVIEW = 'results/mcf10a_processed_source_access_saved_review_v1.json'
SOURCE_CLOSURE = 'results/mcf10a_processed_source_access_preservation_v1.json'
SOURCE_WORKER = 'scripts/acquire_mcf10a_processed_sources_v1.py'
MEMBERS = (
    ('wellcomeopenres-3-15665-s0005.tgz', 'e55f0a7c-4380-4881-b6ce-de8d4fede08c.csv', 766024, 'delimited'),
    ('wellcomeopenres-3-15665-s0006.tgz', '7d155292-e210-47ad-8d63-a3c5c3946665.txt', 2205505, 'delimited'),
    ('wellcomeopenres-3-15665-s0000.tgz', '1eeb440b-4da4-4d1d-98ed-69c6e760942e.docx', 118373, 'DOCX_index'),
)
REQUIRED_ZIP_PATHS = ('[Content_Types].xml', '_rels/.rels', 'word/document.xml')
OPTIONAL_ZIP_PATHS = ('word/_rels/document.xml.rels', 'docProps/core.xml')
INDEX_COLUMNS = ('name', 'declared_name', 'method', 'flags', 'CRC32', 'compressed_bytes', 'uncompressed_bytes',
                 'local_header_offset', 'payload_start', 'payload_end', 'directory')
LIMITS = {'CPU_seconds': 60, 'whole_wall_seconds': 75, 'RSS_bytes': 536870912,
          'prelaunch_MemAvailable_bytes': 7516192768, 'live_MemAvailable_bytes': 6442450944,
          'CPU_affinity': [0], 'core_limit': 0}
FIXED_PINS = {
    POLICY: '40246077e817f63c7c9b567953fc495d6f65034b9485f7ca8a77981183879a7e',
    'results/resource_budget_phase_v59.json': 'ba9dbc8b316da62ca0c15c3f0dbf34fe2c0c5305b0776c3bf64a498fad55db11',
    SOURCE_PLAN: '6b440b2fd3c507c254ff94adf5080a85931644fadee13c13a8026e6dd8a51b46',
    SOURCE_RESULT: '3f6864bd96b2c23e4822bdb51ed8a49eb4d2b71f5162736fbe4c074f27d0ffac',
    SOURCE_REVIEW: '25f5b590c73f207ee8b16092a6a4b893dff6f6c79ab044533b0fb67fea11c492',
    SOURCE_CLOSURE: 'c443d86da59d63d9d0e3b83e12c03f294691f94b42dd2ece7e8f8633e75ac12d',
    SOURCE_WORKER: '941a18f5637c28d42ecdd4b79e6fb7461d7787c9ed05a6305e325ae2dca4f692',
    'code_history/review_mcf10a_processed_sources_saved_v1.py': '441770cc9a3b9c88c1292ed4b455d7145ea7bab6060ea269db82661f6e221851',
    'results/mcf10a_processed_source_saved_review_failure_v1.json': '8dc36583084b2e671fb4916c1e6947909c43ccb365fa9b7feb2d7878798e5213',
    'code_history/b1_mirror_copy_worker_v1.py': 'f19ff1836cf2f8fcf46621f79b6eab7e787e9645eeafe4cd352b773aa472d12d',
    'code_history/b1_mirror_copy_tests_v1.py': 'fae10b07d0d30d51e0a9925b2170a1baa0d99381e55c71c46f5052db4f4d2531',
    'results/mcf10a_processed_source_structure_mirror_history_v1.json': '8e19530f6d658dbf4154497cf62a28aa172373106818a4a6881bdba694fcfafb',
}
AUTHOR_FILES = ('scripts/inspect_mcf10a_processed_sources_v1.py',
    'tests/test_mcf10a_processed_source_structure_v1.py', 'docs/MCF10A_PROCESSED_SOURCE_STRUCTURE_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_mcf10a_processed_source_structure_root_v1.py'
SAVED_PRODUCER = 'code_history/review_mcf10a_processed_source_structure_saved_v1.py'
APPROVALS = ('results/mcf10a_processed_source_structure_root_review_v1.json',
             'results/mcf10a_processed_source_structure_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER,
    'results/mcf10a_processed_source_structure_saved_review_v1.json',
    'models/mcf10a_processed_source_structure_draft_v1.json', 'models/mcf10a_processed_source_structure_v1.json',
    *APPROVALS, RESULT, 'docs/MCF10A_PROCESSED_SOURCE_STRUCTURE_V1_RESULT.md',
    'results/mcf10a_processed_source_structure_preservation_v1.json',
    'code_history/b1_mirror_copy_worker_v1.py', 'code_history/b1_mirror_copy_tests_v1.py',
    'results/mcf10a_processed_source_structure_mirror_history_v1.json')
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)


def need(condition, code):
    if not condition:
        raise ValueError(code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def contract_digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': 196608, 'maximum_result_bytes': 16384,
        'independent_saved_review_maximum_bytes': 49152,
        'result_path': RESULT, 'new_private_bytes': 0, 'private_input_files': 4, 'limits': dict(LIMITS),
        'header_limits': {'raw_record_bytes': 4096, 'fields': 256, 'combined_encoded_metadata_bytes': 8192,
            'encoding': 'strict UTF-8 with optional initial BOM', 'delimiters': [',', '\t', ';'],
            'multiline_header': False, 'first_terminator_only_no_lookahead': True},
        'ZIP_limits': {'package_bytes': 131072, 'entries': 128, 'central_directory_bytes': 32768,
            'encoded_summary_bytes': 4096, 'entry_decompression': False, 'inner_CRC_verification': False},
        'source_members': [list(row) for row in MEMBERS],
        'scope': 'First physical text-record metadata and DOCX ZIP index compatibility only; no data rows, IDs, Methods XML, numeric values, extraction or HTTP.'}


def require_plan(plan, frozen=True):
    need(all(plan.get(key) == value for key, value in profile_contract().items())
         and plan.get('status') in ('DRAFT', 'FROZEN') and set(plan.get('input_sha256', {})) == set(INPUTS)
         and plan.get('phase_files') == list(PHASE_FILES)
         and re.fullmatch('[0-9a-f]{64}', str(plan.get('metadata_contract_sha256', ''))), 'PLAN_CONTRACT')
    if frozen:
        need(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'FROZEN_APPROVALS')


def read_first_record(stream):
    """Decode only the bounded first physical record, with no data lookahead."""
    raw = bytearray(); terminator = 'EOF'
    for _ in range(4096):
        byte = stream.read(1)
        need(isinstance(byte, bytes) and len(byte) <= 1, 'HEADER_STREAM_CONTRACT')
        if not byte:
            break
        raw.extend(byte)
        if byte in (b'\r', b'\n'):
            terminator = 'CR' if byte == b'\r' else 'LF'
            break
    else:
        raise ValueError('HEADER_RECORD_LIMIT')
    body = bytes(raw[:-1] if terminator != 'EOF' else raw)
    need(body, 'HEADER_EMPTY')
    try:
        text = body.decode('utf-8-sig', errors='strict')
    except UnicodeError:
        raise ValueError('HEADER_UTF8') from None
    need(all(ord(character) >= 32 or character == '\t' for character in text), 'HEADER_CONTROL')
    candidates = []
    for delimiter in (',', '\t', ';'):
        try:
            rows = list(csv.reader([text], delimiter=delimiter, strict=True, skipinitialspace=False))
        except csv.Error:
            continue
        if len(rows) == 1 and len(rows[0]) > 1:
            candidates.append((delimiter, rows[0]))
    need(len(candidates) == 1, 'HEADER_NO_UNIQUE_DELIMITER')
    delimiter, fields = candidates[0]
    need(len(fields) <= 256, 'HEADER_FIELD_LIMIT')
    positions = {}
    for index, label in enumerate(fields):
        positions.setdefault(label, []).append(index)
    return {'encoding': 'UTF-8', 'UTF8_BOM': body.startswith(b'\xef\xbb\xbf'), 'delimiter': delimiter,
        'fields': fields, 'column_count': len(fields), 'blank_columns': positions.get('', []),
        'duplicate_label_groups': [indices for indices in positions.values() if len(indices) > 1],
        'record_bytes': len(raw), 'record_sha256': hashlib.sha256(raw).hexdigest(),
        'terminator': terminator, 'data_records_decoded': 0}


def _safe_zip_name(name):
    need(name and len(name.encode('utf-8')) <= 256 and '\\' not in name and not name.startswith('/')
         and re.match('^[A-Za-z]:', name) is None and all(ord(char) >= 32 for char in name), 'ZIP_PATH')
    parts = PurePosixPath(name).parts
    need('..' not in parts and len(parts) <= 8, 'ZIP_PATH')
    return str(PurePosixPath(name))


def _ordinary_extra(extra):
    position = 0
    while position < len(extra):
        need(position+4 <= len(extra), 'ZIP_EXTRA')
        kind, size = struct.unpack_from('<HH', extra, position)
        position += 4
        need(kind != 1 and position+size <= len(extra), 'ZIP64_OR_EXTRA')
        position += size


def inspect_docx_index(data):
    """Inspect ZIP directory/local metadata in opaque RAM; never open entries."""
    need(isinstance(data, bytes) and 22 <= len(data) <= 131072 and data.startswith(b'PK\x03\x04'), 'ZIP_PACKAGE_SIZE_MAGIC')
    end = data.rfind(b'PK\x05\x06', max(0, len(data)-65557))
    need(end >= 0 and end+22 <= len(data), 'ZIP_EOCD')
    _, disk, cd_disk, disk_count, count, cd_size, cd_start, comment = struct.unpack_from('<4s4H2IH', data, end)
    need(disk == cd_disk == 0 and disk_count == count and 0 < count <= 128
         and cd_size <= 32768 and cd_start+cd_size == end and end+22+comment == len(data), 'ZIP_DIRECTORY_BOUNDS')
    try:
        with zipfile.ZipFile(io.BytesIO(data), 'r') as archive:
            infos = archive.infolist()
            need(len(infos) == count and archive.start_dir == cd_start, 'ZIP_DIRECTORY_COUNT')
    except (zipfile.BadZipFile, UnicodeError, NotImplementedError, struct.error):
        raise ValueError('ZIP_DIRECTORY_FORMAT') from None
    offsets = sorted(info.header_offset for info in infos)
    need(len(set(offsets)) == count and offsets[0] == 0, 'ZIP_LOCAL_OFFSETS')
    next_offsets = dict(zip(offsets, [*offsets[1:], cd_start]))
    names, rows = set(), []
    for info in infos:
        declared = info.orig_filename; name = _safe_zip_name(declared)
        need(name not in names, 'ZIP_DUPLICATE_PATH'); names.add(name)
        need(info.compress_type in (0, 8) and info.flag_bits & ~0x080e == 0
             and info.extract_version < 45 and info.volume == 0, 'ZIP_METHOD_FLAGS_VERSION')
        need(info.compress_type != 0 or info.compress_size == info.file_size, 'ZIP_STORED_SIZE')
        _ordinary_extra(info.extra)
        directory = info.is_dir(); file_kind = stat.S_IFMT(info.external_attr >> 16)
        need(file_kind in (0, stat.S_IFREG, stat.S_IFDIR)
             and (file_kind == 0 or (file_kind == stat.S_IFDIR) == directory)
             and (not directory or info.file_size == 0), 'ZIP_FILE_TYPE')
        offset, boundary = info.header_offset, next_offsets[info.header_offset]
        need(0 <= offset and offset+30 <= boundary <= cd_start, 'ZIP_LOCAL_BOUNDS')
        values = struct.unpack_from('<4s5H3I2H', data, offset)
        signature, version, flags, method, _, _, crc, compressed, expanded, name_length, extra_length = values
        payload_start = offset+30+name_length+extra_length
        need(signature == b'PK\x03\x04' and version < 45 and flags == info.flag_bits
             and method == info.compress_type and payload_start <= boundary, 'ZIP_LOCAL_HEADER')
        local_name_bytes = data[offset+30:offset+30+name_length]
        try:
            local_name = local_name_bytes.decode('utf-8' if flags & 0x800 else 'cp437', errors='strict')
        except UnicodeError:
            raise ValueError('ZIP_LOCAL_NAME') from None
        need(local_name == declared, 'ZIP_LOCAL_NAME')
        _ordinary_extra(data[offset+30+name_length:payload_start])
        payload_end = payload_start+info.compress_size
        need(payload_end <= boundary, 'ZIP_PAYLOAD_BOUNDS')
        if flags & 8:
            need(crc in (0, info.CRC) and compressed in (0, info.compress_size)
                 and expanded in (0, info.file_size) and boundary-payload_end in (12, 16), 'ZIP_DESCRIPTOR_BOUNDS')
            need(struct.unpack_from('<III', data, boundary-12) == (info.CRC, info.compress_size, info.file_size), 'ZIP_DESCRIPTOR_FIELDS')
            if boundary-payload_end == 16:
                need(data[payload_end:payload_end+4] == b'PK\x07\x08', 'ZIP_DESCRIPTOR_SIGNATURE')
        else:
            need((crc, compressed, expanded) == (info.CRC, info.compress_size, info.file_size)
                 and payload_end == boundary, 'ZIP_LOCAL_SIZES_CRC')
        rows.append([name, declared, info.compress_type, flags, info.CRC, info.compress_size,
                     info.file_size, offset, payload_start, payload_end, directory])
    need(set(REQUIRED_ZIP_PATHS) <= names and all(not row[-1] for row in rows if row[0] in REQUIRED_ZIP_PATHS), 'ZIP_REQUIRED_DOCX_PATHS')
    by_name = {row[0]: row for row in rows}
    selected = [by_name[name] for name in (*REQUIRED_ZIP_PATHS, *OPTIONAL_ZIP_PATHS) if name in by_name]
    result = {'schema': 'mcf10a_docx_index_v1', 'package_bytes': len(data), 'package_sha256': hashlib.sha256(data).hexdigest(),
        'entry_count': count, 'central_directory_offset': cd_start, 'central_directory_bytes': cd_size,
        'central_directory_sha256': hashlib.sha256(data[cd_start:cd_start+cd_size]).hexdigest(),
        'entry_columns': list(INDEX_COLUMNS), 'entry_manifest_sha256': contract_digest(rows), 'selected_entries': selected,
        'EOCD_comment_bytes': comment, 'inner_CRC_verified': False, 'Methods_XML_read': False, 'entry_decompression_calls': 0,
        'package_kind': 'ZIP_with_required_DOCX_paths_only'}
    need(len(encoded(result)) <= 4096, 'ZIP_SUMMARY_LIMIT')
    return result


def contracts():
    """Only accepted public StageA evidence; never stat/open the private cache."""
    verify_map(FIXED_PINS)
    source_plan, source, _, _ = source_evidence()
    inventory = source['private_journal']['files']
    targets = []
    for (archive, member, size, kind), declared, result in zip(MEMBERS, source_plan['archives'], source['archive_results']):
        need(archive == declared['name'] == result['name'], 'SOURCE_ARCHIVE_ORDER')
        targets.append({'archive': archive, 'member_name': member, 'member_bytes': size, 'kind': kind,
            'archive_bytes': declared['bytes'], 'archive_sha256': inventory[archive]['sha256'],
            'source_member_inventory_sha256': result['validation']['member_inventory_sha256']})
    return {'schema': 'mcf10a_processed_source_structure_metadata_v1',
        'source_protocol_sha256': FIXED_PINS[SOURCE_PLAN], 'source_result_sha256': FIXED_PINS[SOURCE_RESULT],
        'source_review_sha256': FIXED_PINS[SOURCE_REVIEW], 'source_closure_sha256': FIXED_PINS[SOURCE_CLOSURE],
        'private_path': str(PRIVATE), 'private_inventory': inventory,
        'source_inventory_file_sha256': source['inventory_file_sha256'], 'targets': targets}


def verify_map(mapping):
    for name, checksum in mapping.items():
        path = ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and path.is_file()
             and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
             and digest(path) == checksum, 'PUBLIC_PIN_CHANGED')


def source_evidence():
    """Authenticate parent maps before using their public structural facts."""
    verify_map(FIXED_PINS)
    source_plan, source = read(ROOT/SOURCE_PLAN), read(ROOT/SOURCE_RESULT)
    verify_map(source_plan['input_sha256']); verify_map(source_plan['approval_sha256'])
    closure = read(ROOT/SOURCE_CLOSURE)
    verify_map({name: row['sha256'] for name, row in closure['entries'].items()})
    need(all((ROOT/name).stat().st_size == row['bytes'] for name, row in closure['entries'].items()), 'SOURCE_CLOSURE_SIZE')
    prior = read(ROOT/SOURCE_REVIEW)
    need(source_plan['status'] == 'FROZEN' and source['passed'] is True and source['failure'] is None
         and source['protocol_sha256'] == FIXED_PINS[SOURCE_PLAN]
         and source['input_sha256'] == source_plan['input_sha256']
         and source['approval_sha256'] == source_plan['approval_sha256']
         and source['all_public_pins_unchanged_after'] is True, 'SOURCE_COMPLETED')
    need(prior['passed'] is True and prior['preservation_passed'] is True
         and prior['source_acquisition_passed'] is True and prior['protocol_sha256'] == FIXED_PINS[SOURCE_PLAN]
         and prior['result_sha256'] == FIXED_PINS[SOURCE_RESULT], 'SOURCE_INDEPENDENT_REVIEW')
    need(closure['preservation_passed'] is True and closure['source_acquisition_passed'] is True
         and closure['independent_replay_passed'] is True and closure['private_files_retained_unchanged'] == 4
         and closure['private_future_writes'] == 0 and closure['original_saved_checker_still_failed'] is True
         and closure['relative_wrapper_preflight_rejected_before_private'] is True
         and closure['actual_private_saved_replays'] == 1, 'SOURCE_HISTORY_PRESERVED')
    names = [row[0] for row in MEMBERS]
    need(source['completed_archives'] == names and source['unattempted_archives'] == []
         and source['private_journal']['path'] == str(PRIVATE)
         and source['private_journal']['maximum_bytes'] == 2097152
         and set(source['private_journal']['files']) == {*names, 'inventory.json'}
         and source['HEAD_verified'] is False, 'SOURCE_ARCHIVES_PRIVATE_SCOPE')
    return source_plan, source, prior, closure


def authenticate(plan):
    need(all(plan['input_sha256'].get(name) == checksum for name, checksum in FIXED_PINS.items()), 'FIXED_SOURCE_PINS')
    verify_map(plan['input_sha256']); source_evidence()


def verify_approvals(plan):
    verify_map(plan['approval_sha256'])
    need(all(read(ROOT/name)['passed'] is True for name in plan['approval_sha256']), 'APPROVAL_PASSED')


def private_inventory(expected):
    st = PRIVATE.lstat()
    need(PRIVATE.is_dir() and not PRIVATE.is_symlink() and PRIVATE.resolve() == PRIVATE
         and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700, 'PRIVATE_ROOT')
    need(set(expected) == {name for name, _, _, _ in MEMBERS}|{'inventory.json'}
         and {path.name for path in PRIVATE.iterdir()} == set(expected), 'PRIVATE_NAMES')
    logical, allocated = st.st_size, st.st_blocks*512
    observed = {}
    for name in expected:
        path = PRIVATE/name; row = path.lstat()
        need(path.is_file() and not path.is_symlink() and row.st_uid == os.getuid()
             and row.st_nlink == 1 and stat.S_IMODE(row.st_mode) == 0o600, 'PRIVATE_FILE_MODE')
        observed[name] = {'bytes': row.st_size, 'allocated_bytes': row.st_blocks*512, 'sha256': digest(path)}
        logical += row.st_size; allocated += row.st_blocks*512
    need(observed == expected and max(logical, allocated) <= 2097152, 'PRIVATE_BYTES_HASH_ALLOCATION')
    return {'files': observed, 'logical_bytes': logical, 'allocated_bytes': allocated}


def load_source_tools():
    verify_map({SOURCE_WORKER: FIXED_PINS[SOURCE_WORKER]})
    spec = importlib.util.spec_from_file_location('immutable_stage_A_opaque_tools', ROOT/SOURCE_WORKER)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class MemberStream:
    """One already authenticated tar member; hash bytes without interpreting."""
    def __init__(self, reader, size):
        self.reader, self.remaining = reader, size
        self.checksum = hashlib.sha256()
    def read(self, count):
        need(type(count) is int and count > 0, 'MEMBER_READ_BOUND')
        count = min(count, self.remaining)
        if not count:
            return b''
        chunk = self.reader.exact(count)
        self.remaining -= len(chunk); self.checksum.update(chunk)
        return chunk


def inspect_target(target, source_entry, tools):
    """Fresh outer integrity pass; second pass decodes only permitted metadata."""
    path = PRIVATE/target['archive']
    try:
        validation = tools.inspect_tgz(path)
    except Exception:
        raise ValueError('SOURCE_OUTER_CONTAINER') from None
    need(validation == source_entry['validation'] and validation['member_count'] == validation['regular_files'] == 1,
         'SOURCE_SINGLE_MEMBER')
    member = validation['members'][0]
    need(member['kind'] == 'file' and member['name'] == target['member_name']
         and member['bytes'] == target['member_bytes'], 'SOURCE_MEMBER_DESCRIPTOR')
    chunks = tools._gzip_chunks(path, 33554432)
    reader = tools._ExpandedReader(chunks)
    try:
        try:
            info = tools.tarfile.TarInfo.frombuf(reader.exact(512), encoding='utf-8', errors='strict')
        except Exception:
            raise ValueError('SOURCE_MEMBER_HEADER') from None
        need(tools._member_name(info.name, False) == target['member_name'] and info.size == target['member_bytes'], 'SOURCE_MEMBER_REPLAY')
        stream = MemberStream(reader, info.size)
        if target['kind'] == 'delimited':
            report = read_first_record(stream)
            while stream.remaining:
                stream.read(min(65536, stream.remaining))
        else:
            need(info.size == 118373 and info.size <= 131072, 'DOCX_MEMBER_SIZE')
            pieces = []
            while stream.remaining:
                pieces.append(stream.read(min(65536, stream.remaining)))
            report = inspect_docx_index(b''.join(pieces))
        need(stream.checksum.hexdigest() == member['sha256'], 'SOURCE_MEMBER_HASH')
        return report, member['sha256']
    finally:
        chunks.close()


def intake(plan):
    metadata = contracts()
    need(contract_digest(metadata) == plan['metadata_contract_sha256'], 'METADATA_CONTRACT_CHANGED')
    before = private_inventory(metadata['private_inventory'])
    need(before['files']['inventory.json']['sha256'] == metadata['source_inventory_file_sha256'], 'SOURCE_INVENTORY_HASH')
    inventory = read(PRIVATE/'inventory.json')
    source_plan = read(ROOT/SOURCE_PLAN)
    need(inventory['protocol_sha256'] == FIXED_PINS[SOURCE_PLAN]
         and inventory['input_sha256'] == source_plan['input_sha256']
         and inventory['metadata_contract_sha256'] == source_plan['metadata_contract_sha256']
         and inventory['completed_archives'] == [row[0] for row in MEMBERS]
         and inventory['unattempted_archives'] == [] and inventory['failure'] is None
         and inventory['extraction_or_member_interpretation'] is False, 'SOURCE_PRIVATE_INVENTORY')
    tools = load_source_tools(); headers, hashes, docx = {}, {}, None
    try:
        need([entry['name'] for entry in inventory['archives']] == [target['archive'] for target in metadata['targets']], 'SOURCE_ENTRY_ORDER')
        for target, entry in zip(metadata['targets'], inventory['archives']):
            # StageA's canonical serialization used ASCII escaping. Names in
            # these three frozen member records are ASCII; retain its convention.
            body = (json.dumps(entry['validation']['members'], sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
            need(hashlib.sha256(body).hexdigest() == target['source_member_inventory_sha256'], 'SOURCE_MEMBER_INVENTORY')
            report, hashes[target['archive']] = inspect_target(target, entry, tools)
            if target['kind'] == 'delimited':
                headers[target['archive']] = report
                need(len(encoded(headers)) <= 8192, 'COMBINED_HEADER_METADATA_LIMIT')
            else:
                docx = report
        need(docx is not None and len(headers) == 2, 'ALL_THREE_METADATA_TARGETS')
    finally:
        need(private_inventory(metadata['private_inventory']) == before, 'PRIVATE_CHANGED_AFTER_INSPECTION')
    return {'text_headers': headers, 'DOCX_index': docx, 'source_member_sha256': hashes,
        'source_inventory_file_sha256': metadata['source_inventory_file_sha256'],
        'private_input_inventory_sha256': contract_digest(before['files']),
        'all4_private_files_unchanged_before_after': True,
        'data_records_decoded': 0, 'Methods_XML_read': False, 'inner_entry_CRC_verified': False,
        'entry_decompression_calls': 0, 'extraction_calls': 0, 'HTTP_calls': 0, 'new_private_bytes': 0,
        'format_scope': 'First physical-record header compatibility, not all-row delimiter/schema proof; ZIP path/index compatibility, not DOCX XML conformance.'}


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY)
    code = sum((ROOT/name).stat().st_size for name in plan['phase_files'] if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = policy['open_phases'][PHASE]['maximum_complete_project_bytes']-code
    future += sum(row['remaining_bytes'] for name, row in policy['open_phases'].items() if name != PHASE)
    future += policy['reserved_future_output_bytes']
    private = sum(policy.get('new_private_caches', {}).values())
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(0 <= code <= 196608 and project+future < policy['maximum_project_path_visible_bytes']
         and shutil.disk_usage(ROOT).free-extra-future-private >= policy['minimum_filesystem_free_bytes']
         and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
         and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime <= 60, 'RESOURCE_LIMIT')
    return {'complete_phase_bytes_plus_pending': code, 'project_bytes_plus_pending': project,
        'remaining_project_bytes': future, 'root_free_bytes': shutil.disk_usage(ROOT).free-extra,
        'MemAvailable_bytes': memory, 'CPU_seconds': usage.ru_utime+usage.ru_stime}


def run(protocol, expected):
    plan = read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    need(digest(protocol) == expected, 'PROTOCOL_CHANGED')
    output = ROOT/RESULT
    need(not output.exists() and not output.is_symlink(), 'FRESH_RESULT_REQUIRED')
    os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    started = time.monotonic(); before = resources(plan, prelaunch=True)
    result = {'schema': 'mcf10a_processed_source_structure_result_v1', 'passed': False, 'failure': None,
        'protocol_sha256': expected, 'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'metadata_contract_sha256': plan['metadata_contract_sha256'], 'resources_before': before,
        'data_records_decoded': 0, 'Methods_XML_read': False, 'inner_entry_CRC_verified': False,
        'HTTP_calls': 0, 'new_private_bytes': 0}
    try:
        result.update(intake(plan)); authenticate(plan); verify_approvals(plan)
        need(digest(protocol) == expected, 'PROTOCOL_CHANGED_AFTER_INSPECTION')
        result.update(all_public_pins_unchanged_after=True, elapsed_seconds=time.monotonic()-started)
        result['resources_after'] = resources(plan, extra=len(encoded(result)))
        result['passed'] = True
    except Exception as error:
        code = str(error)
        if re.fullmatch('[A-Z0-9_]{1,80}', code) is None:
            code = 'UNEXPECTED_'+type(error).__name__
        result['failure'] = {'type': type(error).__name__, 'code': code}
    payload = encoded(result)
    if len(payload) > 16384:
        result = {key: result[key] for key in ('schema', 'protocol_sha256', 'input_sha256', 'approval_sha256', 'metadata_contract_sha256')}
        result.update(passed=False, failure={'type': 'ValueError', 'code': 'RESULT_CAP'},
                      unretained_candidate_bytes=len(payload), unretained_candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload = encoded(result)
    code = sum((ROOT/name).stat().st_size for name in plan['phase_files'] if (ROOT/name).is_file())
    need(len(payload) <= 16384 and code+len(payload) <= 196608, 'HARD_RESULT_PHASE_CAP')
    with output.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({'passed': result['passed'], 'result_sha256': digest(output), 'result_bytes': len(payload)}))
    return int(not result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    args = parser.parse_args(); raise SystemExit(run(args.run, args.sha256))
