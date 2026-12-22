"""B2 identifier columns and bounded Methods paragraphs; outcomes stay opaque."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import time
import xml.parsers.expat
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'mcf10a_processed_source_annotations_v1'
RESULT = 'results/mcf10a_processed_source_annotations_v1.json'
POLICY = 'results/resource_budget_phase_v61.json'
PRIVATE = Path('/home/ubuntu/.cache/vhcell-mcf10a-processed-annotations-v1')
B1_WORKER = 'scripts/inspect_mcf10a_processed_sources_v1.py'
B1_PLAN = 'models/mcf10a_processed_source_structure_v1.json'
B1_RESULT = 'results/mcf10a_processed_source_structure_v1.json'
B1_REVIEW = 'results/mcf10a_processed_source_structure_saved_review_v1.json'
B1_CLOSURE = 'results/mcf10a_processed_source_structure_preservation_v1.json'
REFERENCE_RESULT = 'results/source_birth_bounds_v2.json'
REFERENCE_REVIEW = 'results/source_birth_bounds_saved_review_v2.json'
REFERENCE_CLOSURE = 'results/source_birth_bounds_preservation_v2.json'
FIXED_PINS = {
    POLICY: 'e536afc9b0be016381985670d227855fa295ab3af21ef2172b7c2fa484cdb759',
    B1_WORKER: '81bbf4a73a429722b8d2124313f65d2648eb975f6357c8a80de6ee6b400dc4f5',
    B1_PLAN: '64a6c1bf3b23b368f6d5a847fbd0c5a481c1ae89438fe709c153cbc9b4159de6',
    B1_RESULT: '33c3c68ac110fccb78b6bdcddd0a5270b68ef77965a70220d57b592d8acc8f4b',
    B1_REVIEW: 'd634fbb56407a55375f9762fa78742ace453f2cd1375f97fce2ee0e6a74317e5',
    B1_CLOSURE: 'b5b1b8caf68fdcea8f9c3bb301741ee309d2b5e6d8254da07b618b01f917adbc',
    REFERENCE_RESULT: '9e9a607c68e603842fded721e3d6c2d0e9c503eba57191a9c7ddf03a8b29e25b',
    REFERENCE_REVIEW: '9debff6ef160a6e6c1f47c3944f0424d9bdc600fb91a09966964d87616d0335e',
    REFERENCE_CLOSURE: '9acd04e162a01f1b179131bfd610a7cf589399494813cbd49b0536df5386dc0f',
}
AUTHOR_FILES = ('scripts/inspect_mcf10a_processed_source_annotations_v1.py',
    'tests/test_mcf10a_processed_source_annotations_v1.py', 'docs/MCF10A_PROCESSED_SOURCE_ANNOTATIONS_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_mcf10a_processed_source_annotations_root_v1.py'
SAVED_PRODUCER = 'code_history/review_mcf10a_processed_source_annotations_saved_v1.py'
APPROVALS = ('results/mcf10a_processed_source_annotations_root_review_v1.json',
             'results/mcf10a_processed_source_annotations_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER,
    'results/mcf10a_processed_source_annotations_saved_review_v1.json',
    'models/mcf10a_processed_source_annotations_draft_v1.json', 'models/mcf10a_processed_source_annotations_v1.json',
    *APPROVALS, RESULT, 'docs/MCF10A_PROCESSED_SOURCE_ANNOTATIONS_V1_RESULT.md',
    'results/mcf10a_processed_source_annotations_preservation_v1.json')
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
DATA_FILES = ('table3_identifiers.jsonl', 'table4_identifiers.jsonl', 'Methods_paragraphs.jsonl')
TABLES = (('Table3', 0, (0, 1, 3, 4, 8), 'table3_identifiers.jsonl', 3),
          ('Table4', 1, (0, 1, 2), 'table4_identifiers.jsonl', 1))
MAX_ROWS = 65536
MAX_RECORD = 262144
MAX_SELECTED_FIELD = 16384
MAX_XML = 2097152
MAX_METHODS_TEXT = 262144
LIMITS = {'CPU_seconds': 120, 'whole_wall_seconds': 150, 'RSS_bytes': 536870912,
    'prelaunch_MemAvailable_bytes': 7516192768, 'live_MemAvailable_bytes': 6442450944,
    'CPU_affinity': [0], 'core_limit': 0}
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


class InspectionError(ValueError):
    """Stable error coordinates, never the source's cell or XML contents."""
    def __init__(self, code, row=None, column=None):
        self.code, self.row, self.column = code, row, column
        super().__init__(code)


def need(condition, code, row=None, column=None):
    if not condition: raise InspectionError(code, row, column)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def contract_digest(value): return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''): checksum.update(block)
    return checksum.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def decode_identifier(value, row, column):
    try: text = value.decode('utf-8', errors='strict')
    except UnicodeError: raise InspectionError('IDENTIFIER_UTF8', row, column) from None
    need(all(ord(char) >= 32 or char in '\t\r\n' for char in text), 'IDENTIFIER_CONTROL', row, column)
    return text


def iter_identifier_rows(stream, delimiter, columns, positions, *, initial_skip_LF=False):
    """Validate all field boundaries; buffer/decode only selected cells.

    CR/LF inside quoted fields is retained. Outside quotes CRLF is one row.
    A row's arity is checked before any of its selected cells are decoded.
    Unselected bytes are syntax-scanned, not Unicode/type/missingness-decoded.
    """
    need(delimiter in (b',', b'\t', b';') and type(columns) is int and columns > 0
         and len(set(positions)) == len(positions) and all(type(p) is int and 0 <= p < columns for p in positions), 'ROW_CONTRACT')
    separator = delimiter[0]; selected = set(positions)
    row = 1; column = 0; state = 'start'; record_bytes = 0
    buffers = {}; current = bytearray(); skip_lf = initial_skip_LF
    def field():
        if column in selected: buffers[column] = bytes(current)
        current.clear()
    def finish():
        need(column+1 == columns, 'ROW_FIELD_COUNT', row, column)
        need(row <= MAX_ROWS, 'ROW_COUNT', row)
        return {'row': row, 'values': [decode_identifier(buffers[p], row, p) for p in positions]}
    for chunk in iter(lambda: stream.read(65536), b''):
        need(type(chunk) is bytes and len(chunk) <= 65536, 'ROW_STREAM')
        for byte in chunk:
            if skip_lf:
                skip_lf = False
                if byte == 10: continue
            record_bytes += 1; need(record_bytes <= MAX_RECORD, 'ROW_BYTES', row)
            if state != 'quoted' and byte in (10, 13):
                field(); yield finish()
                row += 1; column = 0; state = 'start'; buffers = {}; record_bytes = 0
                skip_lf = byte == 13
                continue
            if state == 'quoted':
                if byte == 34: state = 'closed'
                elif column in selected: current.append(byte)
            elif state == 'closed':
                if byte == 34:
                    if column in selected: current.append(34)
                    state = 'quoted'
                elif byte == separator:
                    field(); column += 1; state = 'start'
                else: raise InspectionError('ROW_QUOTES', row, column)
            elif byte == separator:
                field(); column += 1; state = 'start'
            elif byte == 34 and state == 'start': state = 'quoted'
            else:
                if column in selected: current.append(byte)
                state = 'bare'
            need(column < columns, 'ROW_FIELD_COUNT', row, column)
            need(len(current) <= MAX_SELECTED_FIELD, 'IDENTIFIER_BYTES', row, column)
    need(state != 'quoted', 'ROW_QUOTES', row, column)
    if record_bytes:
        field(); yield finish()


def gene_census(path, gene_position, genes):
    """Whole-string, case-sensitive exact labels only; never split or strip."""
    counts = dict.fromkeys(genes, 0); rows = blank = unmatched = 0
    with Path(path).open('rb') as stream:
        for line in stream:
            record = json.loads(line); rows += 1
            need(record['row'] == rows, 'CENSUS_ROW_ORDER')
            gene = record['values'][gene_position]
            if gene in counts: counts[gene] += 1
            elif gene == '': blank += 1
            else: unmatched += 1
    return {'rows': rows, 'blank_gene_rows': blank, 'unmatched_or_grouped_gene_rows': unmatched, 'exact_gene_rows': counts}


def extract_methods(stream, sink):
    """Only direct body paragraphs; table/field/object text is never collected."""
    parser = xml.parsers.expat.ParserCreate(namespace_separator='}')
    stack = []; active = None; paragraphs = tables = field_depth = text_bytes = total = 0
    checksum = hashlib.sha256(); text = []; paragraph_bytes = 0
    blocked = {W+name for name in ('tbl', 'fldSimple', 'instrText', 'drawing', 'pict', 'object', 'altChunk', 'del', 'moveFrom')}
    def reject(*args): raise InspectionError('XML_DTD_ENTITY')
    parser.StartDoctypeDeclHandler = reject
    parser.EntityDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    def append(value):
        nonlocal paragraph_bytes, text_bytes
        size = len(value.encode('utf-8')); paragraph_bytes += size; text_bytes += size
        need(paragraph_bytes <= 32768 and text_bytes <= MAX_METHODS_TEXT, 'METHODS_TEXT_BYTES')
        text.append(value)
    def start(tag, attributes):
        nonlocal active, paragraphs, tables, field_depth, paragraph_bytes
        stack.append(tag)
        if len(stack) == 1: need(tag == W+'document', 'XML_DOCUMENT_ROOT')
        if tag == W+'tbl': tables += 1
        if stack == [W+'document', W+'body', W+'p']:
            paragraphs += 1; need(paragraphs <= 8192, 'METHODS_PARAGRAPHS')
            active = paragraphs; text.clear(); paragraph_bytes = 0; field_depth = 0
        if active is not None and not any(name in blocked for name in stack):
            if tag == W+'fldChar':
                kind = attributes.get(W+'fldCharType')
                if kind == 'begin': field_depth += 1
                elif kind == 'end':
                    need(field_depth > 0, 'XML_FIELD_BALANCE'); field_depth -= 1
                elif kind == 'separate': need(field_depth > 0, 'XML_FIELD_BALANCE')
                else: raise InspectionError('XML_FIELD_KIND')
            elif field_depth == 0 and len(stack) >= 2 and stack[-2] == W+'r':
                if tag == W+'tab': append('\t')
                elif tag in (W+'br', W+'cr'): append('\n')
    def end(tag):
        nonlocal active
        if active is not None and stack == [W+'document', W+'body', W+'p']:
            need(field_depth == 0, 'XML_FIELD_BALANCE')
            sink({'paragraph': active, 'text': ''.join(text)}); active = None
        need(stack and stack[-1] == tag, 'XML_FORMAT'); stack.pop()
    def characters(value):
        if active is not None and len(stack) >= 2 and stack[-1] == W+'t' and stack[-2] == W+'r' \
                and field_depth == 0 and not any(name in blocked for name in stack): append(value)
    parser.StartElementHandler = start; parser.EndElementHandler = end; parser.CharacterDataHandler = characters
    try:
        while True:
            chunk = stream.read(min(65536, MAX_XML-total+1))
            need(type(chunk) is bytes, 'XML_STREAM')
            if not chunk: break
            total += len(chunk); need(total <= MAX_XML, 'XML_BYTES'); checksum.update(chunk)
            parser.Parse(chunk, False)
        parser.Parse(b'', True)
    except xml.parsers.expat.ExpatError:
        raise InspectionError('XML_FORMAT') from None
    need(not stack and paragraphs > 0, 'XML_BODY_PARAGRAPHS')
    return {'XML_bytes': total, 'XML_sha256': checksum.hexdigest(), 'paragraphs': paragraphs,
        'table_subtrees_skipped': tables, 'normalized_text_UTF8_bytes': text_bytes,
        'only_direct_body_paragraphs': True, 'table_text_collected': False, 'external_fetch_calls': 0}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': 262144, 'maximum_result_bytes': 65536,
        'independent_saved_review_maximum_bytes': 65536, 'result_path': RESULT,
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': 4194304}, 'limits': dict(LIMITS),
        'table_positions': {'Table3': [0,1,3,4,8], 'Table4': [0,1,2]},
        'table_limits': {'rows_per_table': MAX_ROWS, 'logical_record_bytes': MAX_RECORD, 'selected_field_bytes': MAX_SELECTED_FIELD},
        'Methods_limits': {'entry': 'word/document.xml', 'XML_bytes': MAX_XML,
            'normalized_text_UTF8_bytes': MAX_METHODS_TEXT, 'paragraphs': 8192, 'paragraph_UTF8_bytes': 32768},
        'scope': 'All identifier rows before exact81gene census; fixed approved columns only. Outcome and fit-block ID cells remain opaque. Methods direct body paragraphs are protocol-construction exposure; no table text, external fetch, extraction, fitting or source-stock identity claim.'}


def require_plan(plan, frozen=True):
    need(all(plan.get(key) == value for key, value in profile_contract().items())
        and plan.get('status') in ('DRAFT','FROZEN') and set(plan.get('input_sha256', {})) == set(INPUTS)
        and plan.get('phase_files') == list(PHASE_FILES)
        and re.fullmatch('[0-9a-f]{64}', str(plan.get('metadata_contract_sha256',''))), 'PLAN_CONTRACT')
    if frozen: need(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'FROZEN_APPROVALS')


def verify_map(mapping):
    for name, checksum in mapping.items():
        path = ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and path.is_file()
            and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
            and digest(path) == checksum, 'PUBLIC_PIN_CHANGED')


def load_B1():
    verify_map({B1_WORKER: FIXED_PINS[B1_WORKER]})
    spec = importlib.util.spec_from_file_location('immutable_B1_metadata_tools', ROOT/B1_WORKER)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def verify_closure(name):
    closure = read(ROOT/name)
    verify_map({path: row['sha256'] for path, row in closure['entries'].items()})
    need(all((ROOT/path).stat().st_size == row['bytes'] for path, row in closure['entries'].items()), 'CLOSURE_BYTES')
    return closure


def source_evidence():
    """Public evidence only; verify maps before reading their derived facts."""
    verify_map(FIXED_PINS)
    plan, result = read(ROOT/B1_PLAN), read(ROOT/B1_RESULT)
    verify_map(plan['input_sha256']); verify_map(plan['approval_sha256'])
    closure = verify_closure(B1_CLOSURE); review = read(ROOT/B1_REVIEW)
    need(plan['status'] == 'FROZEN' and result['passed'] is True and result['failure'] is None
        and result['protocol_sha256'] == FIXED_PINS[B1_PLAN]
        and result['input_sha256'] == plan['input_sha256'] and result['approval_sha256'] == plan['approval_sha256']
        and result['all4_private_files_unchanged_before_after'] is True
        and result['all_public_pins_unchanged_after'] is True, 'B1_ACCEPTED_RESULT')
    need(review['passed'] is True and review['preservation_passed'] is True and review['source_structure_passed'] is True
        and review['protocol_sha256'] == FIXED_PINS[B1_PLAN] and review['result_sha256'] == FIXED_PINS[B1_RESULT]
        and closure['preservation_passed'] is True and closure['source_structure_passed'] is True
        and closure['independent_replay_passed'] is True and closure['protocol_sha256'] == FIXED_PINS[B1_PLAN]
        and closure['result_sha256'] == FIXED_PINS[B1_RESULT] and closure['saved_review_sha256'] == FIXED_PINS[B1_REVIEW], 'B1_ACCEPTED_REVIEW_CLOSURE')
    old = load_B1(); old.source_evidence()  # Authenticate the unchanged Stage A maps/history as well.
    bound_closure = verify_closure(REFERENCE_CLOSURE)
    bound, bound_review = read(ROOT/REFERENCE_RESULT), read(ROOT/REFERENCE_REVIEW)
    need(bound['passed'] is True and bound['failure'] is None and bound_review['passed'] is True
        and bound_review['result_sha256'] == FIXED_PINS[REFERENCE_RESULT]
        and bound_closure['preservation_passed'] is True and bound_closure['comparison_bounds_passed'] is True
        and bound_closure['independent_replay_passed'] is True
        and bound_closure['result_sha256'] == FIXED_PINS[REFERENCE_RESULT]
        and bound_closure['saved_review_sha256'] == FIXED_PINS[REFERENCE_REVIEW], 'REFERENCE_GENE_LEDGER_ACCEPTED')
    verify_map(bound['input_sha256']); verify_map(bound['approval_sha256'])
    # Only public row-gene labels are interpreted; none of the numerical bounds.
    column = bound['bounds']['columns'].index('gene')
    genes = [row[column] for row in bound['bounds']['rows']]
    need(len(genes) == len(set(genes)) == 81 and all(isinstance(gene,str) and gene for gene in genes), 'REFERENCE_81_GENE_ORDER')
    return old, result, genes


def contracts():
    """Lazy public-only contract; never open/stat an opaque member or new cache."""
    old, result, genes = source_evidence()
    _, source, _, _ = old.source_evidence()
    tables = []
    expected_labels = (['experiment code','base accession','accession','gene','publication id'],
                       ['Protein','Gene','Description'])
    for ordinal, (name, source_index, positions, output, gene_position) in enumerate(TABLES):
        archive, member, size, kind = old.MEMBERS[source_index]
        header = result['text_headers'][archive]
        need([header['fields'][p] for p in positions] == expected_labels[ordinal]
            and header['column_count'] == (11 if ordinal == 0 else 31), 'B1_APPROVED_HEADER_POSITIONS')
        tables.append({'name': name, 'archive': archive, 'member_name': member, 'member_bytes': size,
            'member_sha256': result['source_member_sha256'][archive], 'header': header,
            'positions': list(positions), 'selected_labels': expected_labels[ordinal],
            'gene_value_position': gene_position, 'output': output})
    archive, member, size, _ = old.MEMBERS[2]
    index = result['DOCX_index']
    entry = next(row for row in index['selected_entries'] if row[0] == 'word/document.xml')
    need(entry[1] == 'word/document.xml' and entry[6] <= MAX_XML and not entry[-1], 'FROZEN_METHODS_XML_ENTRY')
    return {'schema': 'mcf10a_processed_source_annotations_metadata_v1',
        'B1_protocol_sha256': FIXED_PINS[B1_PLAN], 'B1_result_sha256': FIXED_PINS[B1_RESULT],
        'B1_review_sha256': FIXED_PINS[B1_REVIEW], 'B1_closure_sha256': FIXED_PINS[B1_CLOSURE],
        'reference_gene_ledger_sha256': FIXED_PINS[REFERENCE_RESULT], 'reference_genes': genes,
        'reference_gene_order_sha256': contract_digest(genes), 'tables': tables,
        'Methods': {'archive': archive, 'member_name': member, 'member_bytes': size,
            'member_sha256': result['source_member_sha256'][archive], 'DOCX_index': index,
            'XML_entry': entry, 'output': DATA_FILES[2]},
        'source_private_path': str(old.PRIVATE), 'source_private_inventory': source['private_journal']['files'],
        'source_inventory_file_sha256': result['source_inventory_file_sha256']}


def authenticate(plan):
    need(all(plan['input_sha256'].get(name) == value for name, value in FIXED_PINS.items()), 'FIXED_INPUT_PINS')
    verify_map(plan['input_sha256']); source_evidence()


def verify_approvals(plan):
    verify_map(plan['approval_sha256'])
    need(all(read(ROOT/name)['passed'] is True for name in plan['approval_sha256']), 'APPROVAL_PASSED')


@contextmanager
def source_member(target, entry, old, tools):
    """Fresh outer integrity, then hash-only draining around authorized parsing."""
    path = old.PRIVATE/target['archive']
    try: validation = tools.inspect_tgz(path)
    except Exception: raise InspectionError('SOURCE_OUTER_CONTAINER') from None
    need(validation == entry['validation'] and validation['member_count'] == validation['regular_files'] == 1,
        'SOURCE_SINGLE_MEMBER')
    member = validation['members'][0]
    need(member['kind'] == 'file' and member['name'] == target['member_name']
        and member['bytes'] == target['member_bytes'] and member['sha256'] == target['member_sha256'], 'SOURCE_MEMBER_DESCRIPTOR')
    chunks = tools._gzip_chunks(path, 33554432)
    reader = tools._ExpandedReader(chunks)
    try:
        try: info = tools.tarfile.TarInfo.frombuf(reader.exact(512), encoding='utf-8', errors='strict')
        except Exception: raise InspectionError('SOURCE_MEMBER_HEADER') from None
        need(tools._member_name(info.name,False) == target['member_name'] and info.size == target['member_bytes'], 'SOURCE_MEMBER_REPLAY')
        stream = old.MemberStream(reader, info.size)
        try: yield stream
        finally:
            while stream.remaining: stream.read(min(65536,stream.remaining))
            need(stream.checksum.hexdigest() == target['member_sha256'], 'SOURCE_MEMBER_SHA')
    finally: chunks.close()


class DerivedJournal:
    """Three append-only derived files, with room reserved for a final inventory."""
    def __init__(self):
        need(not PRIVATE.exists() and not PRIVATE.is_symlink() and PRIVATE.parent.is_dir(), 'FRESH_DERIVED_CACHE')
        PRIVATE.mkdir(mode=0o700); PRIVATE.chmod(0o700)
        self.streams = {}
        for name in DATA_FILES:
            self.streams[name] = (PRIVATE/name).open('xb',buffering=0)
            (PRIVATE/name).chmod(0o600)
    def snapshot(self, hash_files=True):
        details = PRIVATE.lstat()
        need(PRIVATE.is_dir() and not PRIVATE.is_symlink() and PRIVATE.resolve() == PRIVATE
            and details.st_uid == os.getuid() and stat.S_IMODE(details.st_mode) == 0o700, 'DERIVED_CACHE_MODE')
        need({path.name for path in PRIVATE.iterdir()} <= {*DATA_FILES,'inventory.json'}, 'DERIVED_CACHE_NAMES')
        logical, allocated = details.st_size, details.st_blocks*512; files = {}
        for path in PRIVATE.iterdir():
            row = path.lstat()
            need(stat.S_ISREG(row.st_mode) and not path.is_symlink() and row.st_uid == os.getuid()
                and row.st_nlink == 1 and stat.S_IMODE(row.st_mode) == 0o600, 'DERIVED_FILE_MODE')
            logical += row.st_size; allocated += row.st_blocks*512
            files[path.name] = {'bytes': row.st_size, 'allocated_bytes': row.st_blocks*512}
            if hash_files: files[path.name]['sha256'] = digest(path)
        need(max(logical,allocated) <= 4194304, 'DERIVED_CACHE_CAP')
        return {'files': files, 'logical_bytes': logical, 'allocated_bytes': allocated}
    def append(self, name, record):
        need(name in DATA_FILES, 'DERIVED_OUTPUT_NAME')
        payload = encoded(record)
        # A future inventory<=64KiB and one additional allocation block are
        # reserved before every append; a failed record is never truncated.
        current = self.snapshot(hash_files=False)
        need(max(current['logical_bytes'],current['allocated_bytes'])+len(payload)+65536+4096 <= 4194304,
            'DERIVED_CACHE_RESERVE')
        need(self.streams[name].write(payload) == len(payload), 'DERIVED_SHORT_WRITE')
    def close(self):
        for stream in self.streams.values():
            if not stream.closed: stream.flush(); os.fsync(stream.fileno()); stream.close()
    def finish(self, plan, protocol_sha, metadata_sha, progress, failure):
        self.close(); before = self.snapshot()
        inventory = {'schema': 'mcf10a_processed_annotations_inventory_v1', 'protocol_sha256': protocol_sha,
            'input_sha256': plan['input_sha256'], 'metadata_contract_sha256': metadata_sha,
            'source_B1_result_sha256': FIXED_PINS[B1_RESULT], 'outputs': before['files'],
            'completed_tables': progress['completed_tables'], 'Methods_completed': progress['Methods_completed'],
            'failure': failure, 'outcome_cells_decoded': 0, 'source_private_files_written': 0}
        payload = encoded(inventory)
        need(len(payload) <= 65536 and max(before['logical_bytes'],before['allocated_bytes'])+len(payload)+4096 <= 4194304,
            'DERIVED_INVENTORY_CAP')
        with (PRIVATE/'inventory.json').open('xb') as stream:
            os.fchmod(stream.fileno(),0o600)
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        return self.snapshot()


def inspect_sources(metadata, old, journal, progress):
    inventory = old.read(old.PRIVATE/'inventory.json')
    need(inventory['failure'] is None and inventory['extraction_or_member_interpretation'] is False,
        'SOURCE_PRIVATE_INVENTORY')
    by_archive = {row['name']: row for row in inventory['archives']}
    tools = old.load_source_tools()
    for target in metadata['tables']:
        count = 0
        with source_member(target,by_archive[target['archive']],old,tools) as stream:
            header = old.read_first_record(stream)
            need(header == target['header'], 'FROZEN_TABLE_HEADER')
            for record in iter_identifier_rows(stream,header['delimiter'].encode(),header['column_count'],target['positions'],
                    initial_skip_LF=header['terminator']=='CR'):
                journal.append(target['output'],record); count += 1
        progress['completed_tables'].append(target['name'])
        progress['identifier_rows'][target['name']] = count
    target = metadata['Methods']
    with source_member(target,by_archive[target['archive']],old,tools) as stream:
        package = []
        while stream.remaining: package.append(stream.read(min(65536,stream.remaining)))
        raw = b''.join(package)
        need(old.inspect_docx_index(raw) == target['DOCX_index'], 'FROZEN_DOCX_INDEX')
        try:
            with zipfile.ZipFile(io.BytesIO(raw),'r') as archive:
                info = archive.getinfo('word/document.xml')
                need(info.file_size == target['XML_entry'][6] and info.CRC == target['XML_entry'][4], 'FROZEN_XML_DESCRIPTOR')
                with archive.open(info,'r') as xml_stream:
                    methods = extract_methods(xml_stream,lambda record: journal.append(target['output'],record))
        except (zipfile.BadZipFile,RuntimeError,NotImplementedError):
            raise InspectionError('METHODS_ZIP_CRC_OR_FORMAT') from None
    need(methods['XML_bytes'] == target['XML_entry'][6], 'XML_SIZE_AFTER_EOF')
    methods['selected_XML_CRC_verified'] = True
    progress['Methods_completed'] = True; progress['Methods'] = methods
    journal.close()  # Both complete ID files exist before any descriptive census.
    progress['gene_census'] = {target['name']: gene_census(PRIVATE/target['output'],target['gene_value_position'],metadata['reference_genes'])
        for target in metadata['tables']}
    return progress


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY)
    code = sum((ROOT/name).stat().st_size for name in plan['phase_files'] if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = policy['open_phases'][PHASE]['maximum_complete_project_bytes']-code
    future += sum(row['remaining_bytes'] for name,row in policy['open_phases'].items() if name != PHASE)
    future += policy['reserved_future_output_bytes']
    private_reserve = sum(policy.get('new_private_caches',{}).values())
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(0 <= code <= 262144 and project+future < policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-extra-future-private_reserve >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= 536870912 and usage.ru_utime+usage.ru_stime <= 120, 'RESOURCE_LIMIT')
    return {'complete_phase_bytes_plus_pending': code, 'project_bytes_plus_pending': project,
        'remaining_project_bytes': future, 'reserved_private_bytes': private_reserve,
        'free_bytes_after_pending': shutil.disk_usage(ROOT).free-extra, 'MemAvailable_bytes': memory,
        'CPU_seconds': usage.ru_utime+usage.ru_stime}


def error_record(error):
    if isinstance(error,InspectionError):
        return {key:value for key,value in {'type':type(error).__name__,'code':error.code,'row':error.row,'column':error.column}.items() if value is not None}
    return {'type':type(error).__name__,'code':'UNEXPECTED_'+type(error).__name__}


def run(protocol, expected):
    plan = read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    need(digest(protocol) == expected, 'PROTOCOL_CHANGED')
    output = ROOT/RESULT; need(not output.exists() and not output.is_symlink(), 'FRESH_PUBLIC_RESULT')
    os.umask(0o077); os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    started = time.monotonic(); before = resources(plan,prelaunch=True)
    result = {'schema':'mcf10a_processed_source_annotations_result_v1','passed':False,'failure':None,
        'protocol_sha256':expected,'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'resources_before':before,
        'completed_tables':[],'identifier_rows':{},'Methods_completed':False,
        'numeric_outcome_cells_decoded':0,'fit_block_ID_cells_decoded':0,'numeric_type_missingness_quality_examined':False,
        'HTTP_extraction_source_private_writes':0,'functional_stock_identity_validated':False,'parameter_fitting_or_numeric_validation':False}
    journal = None; old = None; source_before = None
    try:
        metadata = contracts(); need(contract_digest(metadata) == plan['metadata_contract_sha256'],'METADATA_CHANGED')
        old = load_B1(); source_before = old.private_inventory(metadata['source_private_inventory'])
        need(source_before['files']['inventory.json']['sha256'] == metadata['source_inventory_file_sha256'],'SOURCE_INVENTORY_SHA')
        journal = DerivedJournal()
        inspect_sources(metadata,old,journal,result)
        result['reference_gene_order_sha256'] = metadata['reference_gene_order_sha256']
        authenticate(plan); verify_approvals(plan); need(digest(protocol) == expected,'PROTOCOL_CHANGED_AFTER')
        result['all_public_pins_unchanged_after'] = True
        result['resources_after'] = resources(plan,extra=len(encoded(result)))
        result['passed'] = True
    except Exception as error: result['failure'] = error_record(error)
    finally:
        if source_before is not None:
            try:
                need(old.private_inventory(metadata['source_private_inventory']) == source_before,'SOURCE_CHANGED_AFTER')
                result['all4_source_private_files_unchanged_before_after'] = True
            except Exception as error: result['passed'] = False; result['failure'] = error_record(error)
        if journal is not None:
            try: result['private_journal'] = journal.finish(plan,expected,plan['metadata_contract_sha256'],result,result['failure'])
            except Exception as error:
                journal.close(); result['passed'] = False; result['failure'] = error_record(error)
    result['elapsed_seconds'] = time.monotonic()-started
    payload = encoded(result)
    if len(payload) > 65536:
        result = {key:result[key] for key in ('schema','protocol_sha256','input_sha256','approval_sha256','metadata_contract_sha256')}
        result.update(passed=False,failure={'type':'InspectionError','code':'RESULT_CAP'},
            unretained_candidate_bytes=len(payload),unretained_candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload = encoded(result)
    code = sum((ROOT/name).stat().st_size for name in plan['phase_files'] if (ROOT/name).is_file())
    need(len(payload) <= 65536 and code+len(payload) <= 262144,'HARD_RESULT_PHASE_CAP')
    with output.open('xb') as stream: stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({'passed':result['passed'],'result_sha256':digest(output),'result_bytes':len(payload)}))
    return int(not result['passed'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();raise SystemExit(run(args.run,args.sha256))
