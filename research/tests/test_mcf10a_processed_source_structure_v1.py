"""Manufactured first-record and ZIP metadata fixtures; no real inputs."""
import hashlib
import gzip
import importlib.util
import io
import json
from pathlib import Path
import struct
import tarfile
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('structure_fixture', ROOT/'scripts/inspect_mcf10a_processed_sources_v1.py')
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


class HeaderOnly(io.BytesIO):
    def __init__(self, header, poison=b'\xffPOISON numerical row2=123.4'):
        super().__init__(header+poison); self.boundary = len(header)
    def read(self, count):
        assert count == 1 and self.tell() < self.boundary, 'Data record was read or buffered'
        return super().read(count)


@pytest.mark.parametrize('ending', [b'\n', b'\r'])
def test_first_record_never_reads_or_decodes_poison_row2(ending):
    raw = b'\xef\xbb\xbfProtein IDs,Copy number'+ending
    stream = HeaderOnly(raw)
    result = worker.read_first_record(stream)
    assert result['fields'] == ['Protein IDs', 'Copy number']
    assert result['UTF8_BOM'] is True and result['delimiter'] == ','
    assert result['record_bytes'] == stream.tell() == len(raw)
    assert result['record_sha256'] == hashlib.sha256(raw).hexdigest()
    assert result['data_records_decoded'] == 0


def test_fields_keep_blanks_duplicates_quotes_and_whitespace():
    result = worker.read_first_record(io.BytesIO(b' ID,, ID\nignored'))
    assert result['fields'] == [' ID', '', ' ID']
    assert result['blank_columns'] == [1] and result['duplicate_label_groups'] == [[0, 2]]
    result = worker.read_first_record(io.BytesIO(b'"Protein, group";"A""B"\nignored'))
    assert result['fields'] == ['Protein, group', 'A"B'] and result['delimiter'] == ';'
    assert worker.read_first_record(io.BytesIO(b'A"B\tC\n'))['fields'] == ['A"B', 'C']
    assert worker.read_first_record(io.BytesIO(b'A,B'))['terminator'] == 'EOF'


def test_CRLF_is_reported_at_first_CR_without_consuming_LF():
    stream = io.BytesIO(b'A,B\r\nPOISON second record')
    result = worker.read_first_record(stream)
    assert result['terminator'] == 'CR' and result['record_bytes'] == 4
    assert stream.tell() == 4 and stream.read(1) == b'\n'


@pytest.mark.parametrize('payload', [b'A,B\tC\n', b'"unclosed\nPOISON', b'\xff,A\n', b'A\x00,B\n',
    b'plain\n', b'A'*4096, b','.join([b'X']*257)+b'\n'])
def test_header_failures_do_not_expose_chunks_or_scan_later_records(payload):
    with pytest.raises(ValueError) as error:
        worker.read_first_record(io.BytesIO(payload))
    assert 'POISON' not in str(error.value)


def package(extra=(), *, streaming=False, zip64=False):
    class Nonseekable(io.BytesIO):
        def seek(self, *args): raise io.UnsupportedOperation()
        def seekable(self): return False
    raw = Nonseekable() if streaming else io.BytesIO()
    with zipfile.ZipFile(raw, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in worker.REQUIRED_ZIP_PATHS:
            payload = b'POISON Methods paragraph and numeric value 12345'
            if zip64 and name == worker.REQUIRED_ZIP_PATHS[0]:
                with archive.open(name, 'w', force_zip64=True) as stream: stream.write(payload)
            else: archive.writestr(name, payload)
        for name, payload in extra: archive.writestr(name, payload)
    return raw.getvalue()


def central_start(raw):
    end = raw.rfind(b'PK\x05\x06')
    return struct.unpack_from('<I', raw, end+16)[0]


@pytest.mark.parametrize('streaming', [False, True])
def test_DOCX_index_does_not_open_entries_or_interpret_Methods(monkeypatch, streaming):
    raw = package(streaming=streaming)
    def forbidden(*args, **kwargs): raise AssertionError('Entry content opened')
    monkeypatch.setattr(zipfile.ZipFile, 'open', forbidden)
    monkeypatch.setattr(zipfile.ZipFile, 'read', forbidden)
    result = worker.inspect_docx_index(raw)
    assert result['entry_count'] == 3 and result['package_sha256'] == hashlib.sha256(raw).hexdigest()
    assert result['inner_CRC_verified'] is result['Methods_XML_read'] is False
    assert [row[0] for row in result['selected_entries']] == list(worker.REQUIRED_ZIP_PATHS)
    assert 'POISON' not in str(result)


def test_selected_ZIP_rows_have_frozen_whitelist_order():
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w') as archive:
        for name in reversed((*worker.REQUIRED_ZIP_PATHS, *worker.OPTIONAL_ZIP_PATHS)):
            archive.writestr(name, b'opaque')
    report = worker.inspect_docx_index(raw.getvalue())
    assert [row[0] for row in report['selected_entries']] == list((*worker.REQUIRED_ZIP_PATHS, *worker.OPTIONAL_ZIP_PATHS))


def test_stored_ZIP_sizes_must_agree_without_reading_payloads():
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name in worker.REQUIRED_ZIP_PATHS: archive.writestr(name, b'opaque')
    changed = bytearray(raw.getvalue()); directory = central_start(changed)
    struct.pack_into('<I', changed, 22, 99)
    struct.pack_into('<I', changed, directory+24, 99)
    with pytest.raises(ValueError): worker.inspect_docx_index(bytes(changed))


@pytest.mark.parametrize('kind', ['truncated', 'trailing', 'preamble', 'duplicate', 'traversal', 'encrypted',
    'local_name', 'CRC_metadata', 'overlap', 'zip64'])
def test_ZIP_structure_rejects_unsupported_or_inconsistent_layout(kind):
    if kind == 'duplicate':
        with pytest.warns(UserWarning): raw = package([(worker.REQUIRED_ZIP_PATHS[0], b'duplicate')])
    elif kind == 'traversal': raw = package([('../unsafe', b'opaque')])
    else: raw = package(zip64=kind == 'zip64')
    if kind == 'truncated': raw = raw[:-5]
    elif kind == 'trailing': raw += b'extra'
    elif kind == 'preamble': raw = b'extra'+raw
    elif kind in ('encrypted', 'local_name', 'CRC_metadata', 'overlap'):
        changed = bytearray(raw); directory = central_start(raw)
        if kind == 'encrypted':
            struct.pack_into('<H', changed, 6, 1); struct.pack_into('<H', changed, directory+8, 1)
        elif kind == 'local_name': changed[30] ^= 1
        elif kind == 'CRC_metadata': changed[directory+16] ^= 1
        else:
            second = directory+46+struct.unpack_from('<H', raw, directory+28)[0]
            second += struct.unpack_from('<H', raw, directory+30)[0]+struct.unpack_from('<H', raw, directory+32)[0]
            struct.pack_into('<I', changed, second+42, 0)
        raw = bytes(changed)
    with pytest.raises(ValueError): worker.inspect_docx_index(raw)


def test_profile_and_plan_checks_are_lazy(monkeypatch):
    monkeypatch.setattr(worker, 'contracts', lambda: pytest.fail('Actual metadata activated'))
    plan = {**worker.profile_contract(), 'status': 'DRAFT', 'metadata_contract_sha256': 'a'*64,
        'input_sha256': dict.fromkeys(worker.INPUTS, 'b'*64), 'phase_files': list(worker.PHASE_FILES), 'approval_sha256': {}}
    worker.require_plan(plan, frozen=False)
    with pytest.raises(ValueError): worker.require_plan(plan)
    plan['status'] = 'FROZEN'; plan['approval_sha256'] = dict.fromkeys(worker.APPROVALS, 'c'*64)
    worker.require_plan(plan)
    assert len(worker.PHASE_FILES) == len(set(worker.PHASE_FILES)) == 16
    history = ('code_history/b1_mirror_copy_worker_v1.py', 'code_history/b1_mirror_copy_tests_v1.py',
        'results/mcf10a_processed_source_structure_mirror_history_v1.json')
    assert all(name in worker.FIXED_PINS and name in worker.PHASE_FILES for name in history)


def manufactured_cache(tmp_path, monkeypatch):
    """Exercise the complete metadata intake using newly made opaque fixtures."""
    source_spec = importlib.util.spec_from_file_location('synthetic_A_parser', ROOT/worker.SOURCE_WORKER)
    tools = importlib.util.module_from_spec(source_spec); source_spec.loader.exec_module(tools)
    private = tmp_path/'private'; private.mkdir(mode=0o700); private.chmod(0o700)
    docx = io.BytesIO()
    with zipfile.ZipFile(docx, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name in worker.REQUIRED_ZIP_PATHS: archive.writestr(name, b'POISON Methods text')
        archive.writestr('opaque.bin', b'x'*100000)
    with zipfile.ZipFile(docx, 'a') as archive:
        archive.comment = b'_'*(118373-len(docx.getvalue()))
    assert len(docx.getvalue()) == 118373
    source_entries, targets = [], []
    for archive_name, member_name, size, kind in worker.MEMBERS:
        payload = docx.getvalue() if kind == 'DOCX_index' else b'A,B\n'+b'\xffPOISON_row2'*(size//12+1)
        payload = payload[:size]
        assert len(payload) == size
        tar = io.BytesIO()
        with tarfile.open(fileobj=tar, mode='w', format=tarfile.USTAR_FORMAT) as archive:
            member = tarfile.TarInfo(member_name); member.size = len(payload); member.mode = 0o600
            archive.addfile(member, io.BytesIO(payload))
        path = private/archive_name; path.write_bytes(gzip.compress(tar.getvalue(), mtime=0)); path.chmod(0o600)
        validation = tools.inspect_tgz(path)
        source_entries.append({'name': archive_name, 'validation': validation})
        old_bytes = (json.dumps(validation['members'], sort_keys=True, separators=(',', ':'))+'\n').encode()
        targets.append({'archive': archive_name, 'member_name': member_name, 'member_bytes': size,
            'kind': kind, 'source_member_inventory_sha256': hashlib.sha256(old_bytes).hexdigest()})
    source_plan = {'input_sha256': {}, 'metadata_contract_sha256': 'a'*64}
    inventory = {'protocol_sha256': worker.FIXED_PINS[worker.SOURCE_PLAN], **source_plan,
        'completed_archives': [row[0] for row in worker.MEMBERS], 'unattempted_archives': [],
        'failure': None, 'extraction_or_member_interpretation': False, 'archives': source_entries}
    path = private/'inventory.json'; path.write_bytes(worker.encoded(inventory)); path.chmod(0o600)
    expected = {p.name: {'bytes': p.stat().st_size, 'allocated_bytes': p.stat().st_blocks*512, 'sha256': worker.digest(p)}
                for p in private.iterdir()}
    metadata = {'private_inventory': expected, 'source_inventory_file_sha256': expected['inventory.json']['sha256'], 'targets': targets}
    original_read = worker.read
    monkeypatch.setattr(worker, 'PRIVATE', private)
    monkeypatch.setattr(worker, 'contracts', lambda: metadata)
    monkeypatch.setattr(worker, 'load_source_tools', lambda: tools)
    monkeypatch.setattr(worker, 'read', lambda path: source_plan if path == ROOT/worker.SOURCE_PLAN else original_read(path))
    return private, {'metadata_contract_sha256': worker.contract_digest(metadata)}


def test_whole_intake_uses_only_first_record_and_no_ZIP_entry_content(tmp_path, monkeypatch):
    _, plan = manufactured_cache(tmp_path, monkeypatch)
    captured = []; original = worker.csv.reader
    def inspect_tokens(rows, *args, **kwargs):
        rows = list(rows); captured.extend(rows)
        assert all('POISON' not in row for row in rows)
        return original(rows, *args, **kwargs)
    monkeypatch.setattr(worker.csv, 'reader', inspect_tokens)
    monkeypatch.setattr(zipfile.ZipFile, 'open', lambda *a, **k: pytest.fail('Methods entry opened'))
    report = worker.intake(plan)
    assert len(captured) == 6 and all(row == 'A,B' for row in captured)
    assert report['all4_private_files_unchanged_before_after'] is True
    assert report['data_records_decoded'] == report['entry_decompression_calls'] == 0
    assert len(report['text_headers']) == 2 and report['Methods_XML_read'] is False


def test_changed_cached_bytes_reject_before_header_reader(tmp_path, monkeypatch):
    private, plan = manufactured_cache(tmp_path, monkeypatch)
    path = private/worker.MEMBERS[0][0]; path.write_bytes(path.read_bytes()+b'changed')
    monkeypatch.setattr(worker, 'read_first_record', lambda *a: pytest.fail('Unauthenticated header activated'))
    with pytest.raises(ValueError, match='PRIVATE_BYTES_HASH_ALLOCATION'): worker.intake(plan)


def test_late_live_floor_failure_still_preserves_bounded_false_result(tmp_path, monkeypatch):
    (tmp_path/'results').mkdir()
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    plan = {'phase_files': [worker.RESULT], 'input_sha256': {}, 'approval_sha256': {}, 'metadata_contract_sha256': 'a'*64}
    path = tmp_path/'plan.json'; path.write_bytes(worker.encoded(plan))
    for name in ('require_plan', 'authenticate', 'verify_approvals'):
        monkeypatch.setattr(worker, name, lambda *a, **k: None)
    monkeypatch.setattr(worker.os, 'sched_setaffinity', lambda *a: None, raising=False)
    monkeypatch.setattr(worker.resource, 'setrlimit', lambda *a: None)
    monkeypatch.setattr(worker, 'intake', lambda *a: {'all4_private_files_unchanged_before_after': True})
    def floor(plan, extra=0, prelaunch=False):
        if extra: raise ValueError('RESOURCE_LIMIT')
        return {}
    monkeypatch.setattr(worker, 'resources', floor)
    assert worker.run(path, worker.digest(path)) == 1
    result = json.loads((tmp_path/worker.RESULT).read_text())
    assert result['passed'] is False and result['failure']['code'] == 'RESOURCE_LIMIT'


def test_current_resource_policy_accounts_for_parallel_cone_reservation(tmp_path, monkeypatch):
    assert worker.POLICY == 'results/resource_budget_phase_v60.json'
    assert worker.FIXED_PINS['results/resource_budget_phase_v59.json'] == 'ba9dbc8b316da62ca0c15c3f0dbf34fe2c0c5305b0776c3bf64a498fad55db11'
    policy = {'open_phases': {worker.PHASE: {'maximum_complete_project_bytes': 196608},
        'source_invariant_cone_v1': {'remaining_bytes': 262144},
        'documentation': {'remaining_bytes': 16384}}, 'reserved_future_output_bytes': 0,
        'new_private_caches': {}, 'maximum_project_path_visible_bytes': 1090519040,
        'minimum_filesystem_free_bytes': 1073741824}
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    def policy_read(path):
        assert path == tmp_path/'results/resource_budget_phase_v60.json'
        return policy
    monkeypatch.setattr(worker, 'read', policy_read)
    original_text = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda path, *a, **k: 'MemAvailable: 8388608 kB\n'
        if str(path) == '/proc/meminfo' else original_text(path, *a, **k))
    usage = type('Usage', (), {'ru_maxrss': 1, 'ru_utime': 0, 'ru_stime': 0})()
    monkeypatch.setattr(worker.resource, 'getrusage', lambda *a: usage)
    disk = type('Disk', (), {'free': 2**31})()
    monkeypatch.setattr(worker.shutil, 'disk_usage', lambda *a: disk)
    report = worker.resources({'phase_files': []})
    assert report['remaining_project_bytes'] == 196608+262144+16384
