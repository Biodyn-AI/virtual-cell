"""Acquire two neutral study objects, then inspect bounded lexical XLSX previews."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import posixpath
import re
import resource
import shutil
import signal
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'hipsc_workbook_exploration_v1'
POLICY = 'results/resource_budget_phase_v82.json'
POLICY_SHA = '51ebcf31fbf6000f9faed92cdef771c1d475d69239e12a0c4d435b08623eae65'
PRIVATE = Path('/home/ubuntu/.cache/vhcell-hipsc-workbook-exploration-v1')
PUBLIC_CAP, PRIVATE_CAP = 262144, 4194304
RESULT_CAP, EXPLORATION_CAP, INVENTORY_CAP = 98304, 1048576, 65536
EXPANSION_CAP = 67108864
RESULT = 'results/'+PHASE+'.json'
AUTHOR_FILES = ('scripts/inspect_hipsc_workbooks_v1.py',
    'tests/test_hipsc_workbooks_v1.py', 'docs/HIPSC_WORKBOOK_EXPLORATION_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_hipsc_workbooks_root_v1.py'
SAVED_PRODUCER = 'code_history/review_hipsc_workbooks_saved_v1.py'
APPROVALS = ('results/hipsc_workbook_exploration_root_review_v1.json',
    'results/hipsc_workbook_exploration_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER,
    'models/hipsc_workbook_exploration_draft_v1.json',
    'models/hipsc_workbook_exploration_v1.json', *APPROVALS, RESULT,
    'results/hipsc_workbook_exploration_saved_review_v1.json',
    'results/hipsc_workbook_exploration_preservation_v1.json')
INPUTS = (POLICY, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
BASE = 'https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/481/S-EPMC12296481/Files/'
OBJECTS = ({'name': 'object_mmc2.xlsx', 'url': BASE+'mmc2.xlsx', 'expected_bytes': 1493881},
    {'name': 'object_mmc3.xlsx', 'url': BASE+'mmc3.xlsx', 'expected_bytes': 183397})
PRIVATE_NAMES = ('object_mmc2.xlsx', 'object_mmc3.xlsx', 'exploration.json', 'inventory.json')
LIMITS = {'CPU_seconds': 60, 'whole_wall_seconds': 120, 'RSS_bytes': 536870912,
    'request_wall_seconds': 20, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}
NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL = 'http://schemas.openxmlformats.org/package/2006/relationships'
DOCREL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
Q = lambda name: '{'+NS+'}'+name


class GateError(ValueError):
    pass


class ScopeError(GateError):
    pass


def require(condition, code):
    if not condition: raise GateError(code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False)+'\n').encode('utf-8')


def contract_digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    def pairs(items):
        answer = {}
        for key, value in items:
            require(key not in answer, 'DUPLICATE_JSON_KEY'); answer[key] = value
        return answer
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(GateError('NONFINITE_JSON')))


def failure(code, error):
    raw = str(error).encode('utf-8', errors='replace')
    return {'code': code, 'exception_type': type(error).__name__,
        'message': raw[:256].decode('utf-8', errors='ignore'),
        'message_sha256': hashlib.sha256(raw).hexdigest(), 'message_truncated': len(raw)>256}


def text_record(value, cap=256):
    raw = value.encode('utf-8', errors='strict')
    prefix = raw[:max(0, cap)].decode('utf-8', errors='ignore')
    return {'value': prefix, 'utf8_bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
        'truncated': len(prefix.encode('utf-8')) != len(raw)}


def xml_bytes(raw):
    # UTF-8 transitional OOXML only. No DTD or entity expansion is supported.
    raw.decode('utf-8-sig', errors='strict')
    require(b'\x00' not in raw and b'<!DOCTYPE' not in raw.upper()
        and b'<!ENTITY' not in raw.upper(), 'XML_DTD_ENTITY_OR_ENCODING')
    declaration = re.search(br'<\?xml\s[^>]*\bencoding\s*=\s*[\'"]([^\'"]+)', raw[:512], re.I)
    require(declaration is None or declaration[1].lower() in (b'utf-8', b'utf8'), 'XML_ENCODING')
    return raw


def xml_root(raw, expected=None):
    root = ET.fromstring(xml_bytes(raw))
    require(expected is None or root.tag == expected, 'XML_NAMESPACE_OR_ROOT')
    return root


def displayed_text(element):
    if element is None: return ''
    return ''.join((child.text or '') if child.tag == Q('t') else
        ''.join(text.text or '' for text in child if text.tag == Q('t'))
        for child in element if child.tag in (Q('t'), Q('r')))


def safe_part(name):
    require(isinstance(name, str) and name and len(name.encode()) <= 256
        and not name.startswith('/') and '\\' not in name
        and all(piece not in ('.', '..', '') for piece in name.rstrip('/').split('/')), 'UNSAFE_ZIP_PATH')


def package_parts(payload, budget):
    """Reserve declared expansion, then read every member through CRC/EOF once."""
    parts, members = {}, []
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            infos = archive.infolist()
            require(len(infos) <= 256, 'ZIP_MEMBER_CAP')
            names = [info.filename for info in infos]
            require(len(set(names)) == len(names), 'DUPLICATE_ZIP_MEMBER')
            total = sum(info.file_size for info in infos)
            require(total <= budget['remaining'], 'EXPANSION_CAP')
            for info in infos:
                safe_part(info.filename)
                require(not info.flag_bits & 1 and info.compress_type in (0, 8), 'ZIP_ENCRYPTION_OR_METHOD')
                require(not any(word in info.filename.lower() for word in ('vbaproject', 'macrosheet')), 'MACRO_MEMBER')
                require((info.external_attr >> 16) & 0o170000 != 0o120000, 'ZIP_SYMLINK')
            budget['remaining'] -= total
            for info in infos:
                captured, seen = [], 0
                selected = (info.filename in ('[Content_Types].xml', 'xl/workbook.xml',
                    'xl/_rels/workbook.xml.rels', 'xl/sharedStrings.xml', 'xl/styles.xml',
                    'docProps/core.xml', 'docProps/app.xml')
                    or info.filename.startswith('xl/worksheets/') and info.filename.endswith('.xml'))
                with archive.open(info) as stream:
                    while True:
                        block = stream.read(65536)
                        if not block: break
                        seen += len(block)
                        require(seen <= info.file_size, 'ZIP_MEMBER_SIZE')
                        if selected: captured.append(block)
                require(seen == info.file_size, 'ZIP_MEMBER_EOF')
                if selected: parts[info.filename] = b''.join(captured)
                members.append({'name': info.filename, 'compressed_bytes': info.compress_size,
                    'expanded_bytes': info.file_size, 'CRC32': format(info.CRC, '08x')})
    except zipfile.BadZipFile as error:
        raise GateError('ZIP_CRC_OR_FORMAT') from error
    return parts, members, total


def shared_strings(raw):
    if raw is None: return [], 0
    xml_root(raw, Q('sst'))
    strings, count = [], 0
    for _, element in ET.iterparse(io.BytesIO(raw), events=('end',)):
        if element.tag == Q('si'):
            value = displayed_text(element); count += len(value.encode())
            require(len(strings) < 100000 and count <= 8388608, 'SHARED_STRING_CAP')
            strings.append(value); element.clear()
    return strings, count


def styles(raw):
    if raw is None: return {'number_formats': [], 'cell_formats': [{'numFmtId': '0'}]}
    root = xml_root(raw, Q('styleSheet'))
    formats = [{'numFmtId': item.get('numFmtId'), 'formatCode': text_record(item.get('formatCode', ''))}
        for item in root.findall(Q('numFmts')+'/'+Q('numFmt'))]
    cells = [{'numFmtId': item.get('numFmtId', '0')} for item in root.findall(Q('cellXfs')+'/'+Q('xf'))]
    require(len(formats) <= 128 and len(cells) <= 4096, 'STYLE_CAP')
    return {'number_formats': formats, 'cell_formats': cells or [{'numFmtId': '0'}]}


def sheet_part(target):
    require(target and '\\' not in target and '://' not in target, 'SHEET_TARGET')
    name = target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl', target))
    safe_part(name)
    require(name.startswith('xl/worksheets/') and name.endswith('.xml'), 'SHEET_TARGET')
    return name


def preview_sheet(raw, descriptor, strings, cell_formats, totals):
    xml_bytes(raw)
    result = {**descriptor, 'dimension': None,
        'stored_rows': 0, 'stored_cells': 0, 'preview_rows': [],
        'truncation': dict(rows=False, columns=False, cells=False, utf8_bytes=False)}
    # Clear completed rows so a long sheet does not accumulate a full cell tree.
    root_seen, data_seen, stack = False, False, []
    for event, row in ET.iterparse(io.BytesIO(raw), events=('start', 'end')):
        if not root_seen:
            require(event == 'start' and row.tag == Q('worksheet'), 'XML_NAMESPACE_OR_ROOT')
            root_seen = True
        if event == 'start':
            parent = stack[-1] if stack else None
            if row.tag == Q('sheetData'):
                require(parent == Q('worksheet') and not data_seen, 'SHEET_DATA_POSITION')
                data_seen = True
            if row.tag == Q('row'): require(parent == Q('sheetData'), 'ROW_POSITION')
            if parent == Q('sheetData'): require(row.tag == Q('row'), 'SHEET_DATA_CHILD')
            stack.append(row.tag)
            continue
        parent = stack[-2] if len(stack)>1 else None
        stack.pop()
        if row.tag == Q('dimension') and parent == Q('worksheet'): result['dimension'] = row.get('ref')
        if row.tag != Q('row'): continue
        result['stored_rows'] += 1
        cells = list(row)
        require(all(cell.tag == Q('c') for cell in cells), 'ROW_CHILD')
        result['stored_cells'] += len(cells)
        if result['stored_rows'] > 8:
            result['truncation']['rows'] = True; row.clear(); continue
        row_address = row.get('r')
        require(row_address is None or row_address.isdecimal() and int(row_address)>0, 'ROW_ADDRESS')
        shown = {'address': row_address, 'cells': []}; previous, used = 0, set()
        for cell in cells:
            address = cell.get('r')
            if address is None: column = previous+1
            else:
                match = re.fullmatch(r'([A-Z]+)([1-9][0-9]*)', address)
                require(match is not None and (row_address is None or int(match[2]) == int(row_address)), 'CELL_ADDRESS')
                column = 0
                for letter in match[1]: column = column*26+ord(letter)-64
            require(column not in used, 'DUPLICATE_CELL_COLUMN'); used.add(column); previous = column
            if column > 16: result['truncation']['columns'] = True; continue
            if totals['cells_exported'] >= 256: result['truncation']['cells'] = True; continue
            kind, style = cell.get('t', 'n'), cell.get('s')
            require(kind in ('s', 'inlineStr', 'n', 'b', 'd', 'e', 'str'), 'CELL_TYPE')
            require(style is None or style.isdecimal() and int(style)<len(cell_formats), 'CELL_STYLE')
            value = cell.find(Q('v')); inline = cell.find(Q('is'))
            text = None
            if kind == 'inlineStr': text = displayed_text(inline)
            elif value is not None:
                text = value.text or ''
                if kind == 's':
                    require(text.isdecimal() and int(text)<len(strings), 'SHARED_STRING_INDEX')
                    text = strings[int(text)]
            record = None
            if text is not None:
                record = text_record(text, min(512, 4096-totals['utf8_bytes_exported']))
                totals['utf8_bytes_exported'] += len(record['value'].encode())
                result['truncation']['utf8_bytes'] |= record['truncated']
            shown['cells'].append({'address': address, 'column': column, 'type': kind, 'style': style,
                'formula_present': cell.find(Q('f')) is not None, 'cached_value_present': value is not None,
                'value': record})
            totals['cells_exported'] += 1
        result['preview_rows'].append(shown); row.clear()
    require(data_seen, 'SHEET_DATA')
    return result


def explore_workbook(payload, *, expansion_budget=None):
    budget = {'remaining': EXPANSION_CAP} if expansion_budget is None else expansion_budget
    parts, members, expanded = package_parts(payload, budget)
    for name in ('[Content_Types].xml', 'xl/workbook.xml', 'xl/_rels/workbook.xml.rels'):
        require(name in parts, 'MISSING_PACKAGE_PART')
    types = xml_root(parts['[Content_Types].xml'],
        '{http://schemas.openxmlformats.org/package/2006/content-types}Types')
    require(not any('macroenabled' in str(value).lower() or 'vbaproject' in str(value).lower()
        for item in types.iter() for value in item.attrib.values()), 'MACRO_CONTENT_TYPE')
    book = xml_root(parts['xl/workbook.xml'], Q('workbook'))
    relations = xml_root(parts['xl/_rels/workbook.xml.rels'], '{'+REL+'}Relationships')
    mapping = {}
    for item in relations:
        require(item.tag == '{'+REL+'}Relationship' and item.get('Id') not in mapping, 'RELATIONSHIP_ID')
        mapping[item.get('Id')] = item
    strings, string_bytes = shared_strings(parts.get('xl/sharedStrings.xml'))
    style = styles(parts.get('xl/styles.xml'))
    totals = {'cells_exported': 0, 'utf8_bytes_exported': 0}
    sheets = book.findall(Q('sheets')+'/'+Q('sheet'))
    require(0 < len(sheets) <= 16, 'SHEET_COUNT_CAP')
    output = []
    for sheet in sheets:
        relation_id = sheet.get('{'+DOCREL+'}id'); relation = mapping.get(relation_id)
        require(relation is not None and relation.get('Type') == DOCREL+'/worksheet', 'SHEET_RELATIONSHIP')
        require(relation.get('TargetMode', 'Internal') != 'External', 'EXTERNAL_SHEET')
        name = sheet_part(relation.get('Target')); require(name in parts, 'MISSING_WORKSHEET')
        output.append(preview_sheet(parts[name], {'name': text_record(sheet.get('name', '')),
            'sheet_id': sheet.get('sheetId'), 'relationship_id': relation_id, 'part': name,
            'state': sheet.get('state', 'visible')}, strings, style['cell_formats'], totals))
    properties = {}
    for kind in ('core', 'app'):
        prop = parts.get('docProps/'+kind+'.xml'); records = []
        if prop is not None:
            for item in xml_root(prop):
                require(len(records) < 32, 'PROPERTY_CAP')
                records.append({'name': item.tag, 'text': text_record(''.join(item.itertext()))})
        properties[kind] = records
    return {'schema': 'hipsc_workbook_preview_v1', 'CRC_checked_all_members': True,
        'member_count': len(members), 'expanded_bytes': expanded, 'members': members,
        'properties': properties, 'shared_strings': {'count': len(strings), 'utf8_bytes': string_bytes},
        'styles': style, 'sheets': output, 'preview_totals': totals,
        'formulas_evaluated': False, 'table_identity_assigned': False}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl): return None


@contextmanager
def request_deadline():
    def expired(signum, frame): raise TimeoutError('REQUEST_WALL_LIMIT')
    old_handler = signal.signal(signal.SIGALRM, expired)
    old_timer = signal.setitimer(signal.ITIMER_REAL, LIMITS['request_wall_seconds'])
    started = time.monotonic()
    try: yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if old_timer[0]: signal.setitimer(signal.ITIMER_REAL, max(.001, old_timer[0]-(time.monotonic()-started)), old_timer[1])


def capture_object(specification, path, *, opener=None, guard=lambda: None):
    """Retain the response prefix before evaluating status, length or representation."""
    path = Path(path); response = None
    report = {**specification, 'request_attempted': False, 'passed': False, 'failure': None,
        'status': None, 'final_url': None, 'headers': {}, 'received_bytes': 0, 'EOF_observed': False,
        'stop_further_requests': False}
    opener = opener or urllib.request.build_opener(NoRedirect()).open
    descriptor = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    try:
        with os.fdopen(descriptor, 'wb') as stream, request_deadline():
            try:
                report['request_attempted'] = True
                request = urllib.request.Request(specification['url'], headers={'Accept-Encoding': 'identity'})
                try: response = opener(request, timeout=LIMITS['request_wall_seconds'])
                except urllib.error.HTTPError as error: response = error
                report['status'] = getattr(response, 'status', getattr(response, 'code', None))
                final_url = response.geturl(); report['final_url'] = final_url[:2048]
                report['final_url_matches'] = final_url == specification['url']
                report['overlong_headers'] = []
                for name in ('content-length', 'content-type', 'content-encoding', 'location'):
                    values = [str(value) for key, value in response.headers.items() if key.lower() == name]
                    report['headers'][name] = [text_record(value)['value'] for value in values[:8]]
                    if len(values)>8 or any(len(value.encode())>256 for value in values): report['overlong_headers'].append(name)
                while report['received_bytes'] < specification['expected_bytes']+1:
                    guard(); amount = min(65536, specification['expected_bytes']+1-report['received_bytes'])
                    partial_error = None
                    try: block = response.read(amount)
                    except http.client.IncompleteRead as error: block, partial_error = error.partial, error
                    require(type(block) is bytes and len(block) <= amount, 'INVALID_RESPONSE_CHUNK')
                    if not block:
                        if partial_error: raise partial_error
                        report['EOF_observed'] = True; break
                    if stream.write(block) != len(block): raise OSError('SHORT_RAW_WRITE')
                    report['received_bytes'] += len(block)
                    if partial_error: raise partial_error
                stream.flush(); os.fsync(stream.fileno())
            finally:
                if response is not None:
                    primary = __import__('sys').exc_info()[0] is not None
                    try: response.close()
                    except Exception:
                        if not primary: raise
        require(report['status'] == 200 and report.get('final_url_matches') is True, 'HTTP_STATUS_OR_URL')
        require(not report['overlong_headers'], 'HEADER_CAP')
        for name in ('content-length', 'content-type', 'content-encoding'):
            require(len(report['headers'][name]) <= 1, 'DUPLICATE_HEADER')
        length = report['headers']['content-length']
        require(not length or length[0].isascii() and length[0].isdigit()
            and int(length[0]) == specification['expected_bytes'], 'CONTENT_LENGTH')
        encoding = report['headers']['content-encoding']
        require(not encoding or encoding[0].strip().lower() == 'identity', 'CONTENT_ENCODING')
        kind = report['headers']['content-type']
        require(not kind or kind[0].split(';')[0].strip().lower() in
            ('application/octet-stream', 'application/zip', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'), 'CONTENT_TYPE')
        require(report['received_bytes'] == specification['expected_bytes'] and report['EOF_observed'], 'RESPONSE_SIZE')
        report['passed'] = True
    except Exception as error:
        code = str(error) if isinstance(error, GateError) else 'TRANSPORT_OR_WRITE'
        report['failure'] = failure(code, error)
        report['stop_further_requests'] = isinstance(error, ScopeError)
    finally:
        report['received_bytes'] = path.stat().st_size
        report['sha256'] = digest(path)
    return report


def contracts():
    return {'schema': 'hipsc_workbook_exploration_contract_v1', 'objects': list(OBJECTS),
        'study': {'accession': 'S-EPMC12296481', 'PMCID': 'PMC12296481', 'PMID': '40645189',
            'DOI': '10.1016/j.crmeth.2025.101104'},
        'route_metadata': 'https://www.ebi.ac.uk/biostudies/api/v1/studies/S-EPMC12296481/info',
        'file_metadata': 'https://www.ebi.ac.uk/biostudies/api/v1/studies/S-EPMC12296481/files',
        'table_identity_assigned': False, 'cached_caption_size_conflict_unresolved': True,
        'calibration_exploration': True, 'heldout_claim': False, 'numeric_cell_values_cast': False,
        'preview': {'stored_rows_per_sheet': 8, 'columns': 'A:P', 'sheets_per_book': 16,
            'cells_per_book': 256, 'UTF8_value_bytes_per_book': 4096, 'UTF8_bytes_per_cell': 512},
        'ZIP_expansion_bytes_both_objects': EXPANSION_CAP, 'shared_string_count_cap': 100000,
        'shared_string_UTF8_bytes_cap': 8388608, 'XML_scope': 'UTF8 transitional2006 OOXML; no DTD/entities',
        'new_model_LP_ODE_fit_or_MCF10A_transfer': False}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': PUBLIC_CAP, 'maximum_result_bytes': RESULT_CAP,
        'independent_saved_review_maximum_bytes': 49152, 'result_path': RESULT, 'limits': LIMITS,
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': PRIVATE_CAP},
        'maximum_exploration_bytes': EXPLORATION_CAP, 'maximum_inventory_bytes': INVENTORY_CAP,
        'maximum_requests': 2, 'new_model_LP_ODE_calls': 0}


def require_plan(plan, frozen=True):
    require(all(plan.get(key) == value for key, value in profile_contract().items())
        and plan.get('status') in ('DRAFT', 'FROZEN') and plan.get('phase_files') == list(PHASE_FILES)
        and set(plan.get('input_sha256', {})) == set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}', str(plan.get('metadata_contract_sha256', ''))), 'PLAN')
    if frozen:
        require(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'APPROVAL_NAMES')


def authenticate(plan):
    require(plan['input_sha256'].get(POLICY) == POLICY_SHA, 'POLICY_PIN')
    for name, checksum in plan['input_sha256'].items():
        path = ROOT/name
        require(not path.is_symlink() and path.is_file() and digest(path) == checksum, 'INPUT_PIN')


def verify_approvals(plan):
    for name, checksum in plan['approval_sha256'].items():
        require(digest(ROOT/name) == checksum and read(ROOT/name).get('passed') is True, 'APPROVAL')


def private_stat(directory):
    directory = Path(directory)
    if not directory.exists():
        require(not directory.is_symlink(), 'PRIVATE_ALIAS'); return 0
    require(directory.is_dir() and not directory.is_symlink() and directory.resolve() == directory
        and directory.stat().st_mode & 0o777 == 0o700, 'PRIVATE_DIRECTORY')
    total = 0
    for path in directory.iterdir():
        state = path.lstat()
        require(path.name in PRIVATE_NAMES and path.is_file() and not path.is_symlink()
            and state.st_nlink == 1 and state.st_uid == os.getuid() and state.st_mode & 0o777 == 0o600, 'PRIVATE_FILE')
        total += state.st_size
    require(total <= PRIVATE_CAP, 'PRIVATE_CAP')
    return total


def private_snapshot(directory):
    total = private_stat(directory)
    files = {path.name: {'bytes': path.stat().st_size, 'sha256': digest(path)}
        for path in sorted(Path(directory).iterdir())}
    allocated = sum(path.stat().st_blocks*512 for path in Path(directory).iterdir())
    return {'path': str(directory), 'files': files, 'logical_bytes': total, 'allocated_bytes': allocated}


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY)
    phase = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = PUBLIC_CAP-phase+sum(item['remaining_bytes'] for name, item in policy['open_phases'].items() if name != PHASE)
    future += policy['reserved_future_output_bytes']
    private = private_stat(PRIVATE)
    future_private = max(0, sum(policy['new_private_caches'].values())-private)
    free = shutil.disk_usage(ROOT).free
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if not (0 <= phase <= PUBLIC_CAP and project+future < policy['maximum_project_path_visible_bytes']
        and free-extra-future-future_private >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes']
        and usage.ru_utime+usage.ru_stime < LIMITS['CPU_seconds']): raise ScopeError('RESOURCES')
    return {'phase_bytes': phase, 'project_bytes': project, 'free_bytes': free,
        'MemAvailable_bytes': memory, 'private_bytes': private,
        'remaining_public_reserve_bytes': future, 'remaining_private_reserve_bytes': future_private}


def write_private(path, payload, cap):
    path = Path(path); require(len(payload) <= cap and path.parent.resolve() == path.parent, 'OUTPUT_CAP_OR_ALIAS')
    descriptor = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        if stream.write(payload) != len(payload): raise OSError('SHORT_OUTPUT_WRITE')
        stream.flush(); os.fsync(stream.fileno())
    return {'bytes': len(payload), 'sha256': digest(path)}


def inspect_sources(directory, *, specifications=OBJECTS, opener=None, guard=lambda: None):
    """Capture first; interpret only accepted objects, with one shared ZIP budget."""
    directory = Path(directory)
    captures = []
    for specification in specifications:
        capture = capture_object(specification, directory/specification['name'], opener=opener, guard=guard)
        captures.append(capture)
        if capture['stop_further_requests']: break
    workbooks, budget = {}, {'remaining': EXPANSION_CAP}
    for capture in captures:
        preview, problem = None, None
        if capture['passed']:
            try:
                guard()
                preview = explore_workbook((directory/capture['name']).read_bytes(), expansion_budget=budget)
                guard()
            except Exception as error: problem = failure('WORKBOOK_FORMAT_OR_SCOPE', error)
        else: problem = {'code': 'CAPTURE_NOT_ACCEPTED'}
        workbooks[capture['name']] = {'passed': preview is not None and problem is None,
            'preview': preview, 'failure': problem}
    passed = len(captures) == len(specifications) and all(row['passed'] for row in captures)
    passed = passed and all(row['passed'] for row in workbooks.values())
    report = {'audit_completed': len(captures) == len(specifications), 'passed': passed,
        'failure': None if passed else {'code': 'WORKBOOK_EXPLORATION_FAILED'},
        'captures': captures, 'workbooks': workbooks,
        'expanded_bytes_reserved': EXPANSION_CAP-budget['remaining']}
    payload = encoded({'schema': 'hipsc_workbook_private_exploration_v1', **report})
    if len(payload) > EXPLORATION_CAP:
        report.update(passed=False, failure={'code': 'EXPLORATION_CAP'})
        payload = encoded({'schema': 'hipsc_workbook_private_exploration_v1', 'passed': False,
            'failure': report['failure'], 'full_candidate_bytes': len(payload),
            'full_candidate_sha256': hashlib.sha256(payload).hexdigest()})
    try: report['exploration_file'] = write_private(directory/'exploration.json', payload, EXPLORATION_CAP)
    except Exception as error:
        report.update(passed=False, exploration_file_failure=failure('EXPLORATION_WRITE_FAILURE', error))
        report['failure'] = report['failure'] or {'code': 'EXPLORATION_WRITE_FAILURE'}
    return report


def finish_inventory(directory, report):
    report['inventory_finalized'] = False
    try:
        inventory = {'schema': 'hipsc_workbook_inventory_v1', 'captures': report.get('captures', []),
            'workbook_verdicts': {name: {'passed': row['passed'], 'failure': row['failure']}
                for name, row in report.get('workbooks', {}).items()},
            'exploration_file': report.get('exploration_file'), 'passed': report['passed'],
            'exploration_file_failure': report.get('exploration_file_failure'),
            'failure': report.get('failure')}
        write_private(Path(directory)/'inventory.json', encoded(inventory), INVENTORY_CAP)
        report['inventory_finalized'] = True
    except Exception as error:
        report.update(passed=False, private_inventory_failure=failure('INVENTORY_FAILURE', error))
        report['failure'] = report.get('failure') or {'code': 'INVENTORY_FAILURE'}
    try: report['private_journal'] = private_snapshot(directory)
    except Exception as error:
        report.update(passed=False, private_journal=None, private_snapshot_failure=failure('SNAPSHOT_FAILURE', error))
        report['failure'] = report.get('failure') or {'code': 'SNAPSHOT_FAILURE'}


def bounded_result(report):
    payload = encoded(report)
    if len(payload) <= RESULT_CAP: return report
    keep = ('schema', 'protocol_sha256', 'metadata_contract_sha256', 'input_sha256', 'approval_sha256',
        'captures', 'exploration_file', 'inventory_finalized', 'private_journal',
        'exploration_file_failure', 'private_inventory_failure', 'private_snapshot_failure',
        'all_input_pins_unchanged_after')
    answer = {key: report[key] for key in keep if key in report}
    answer.update(passed=False, audit_completed=report.get('audit_completed', False), failure={'code': 'RESULT_CAP'},
        full_candidate_bytes=len(payload), full_candidate_sha256=hashlib.sha256(payload).hexdigest(),
        previews_exported=False, calibration_exploration=True, heldout_claim=False, table_identity_assigned=False)
    require(len(encoded(answer)) <= RESULT_CAP, 'BOUNDED_RESULT_CAP')
    return answer


def run(protocol, expected_sha):
    started = time.monotonic(); os.umask(0o077)
    os.sched_setaffinity(0, {0}); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    require(re.fullmatch('[0-9a-f]{64}', expected_sha) and digest(protocol) == expected_sha, 'PROTOCOL_SHA')
    plan = read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    require(contract_digest(contracts()) == plan['metadata_contract_sha256'], 'CONTRACT_SHA')
    require(not PRIVATE.exists() and not PRIVATE.is_symlink()
        and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'FRESH_STAGE')
    before = resources(plan, prelaunch=True); PRIVATE.mkdir(mode=0o700)
    report = {'schema': 'hipsc_workbook_exploration_result_v1', 'passed': False, 'audit_completed': False,
        'failure': None, 'protocol_sha256': expected_sha, 'metadata_contract_sha256': plan['metadata_contract_sha256'],
        'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'captures': [], 'workbooks': {}, 'resources_before': before, 'all_input_pins_unchanged_after': False,
        'calibration_exploration': True, 'heldout_claim': False, 'table_identity_assigned': False,
        'formulas_evaluated': False, 'numeric_cell_values_cast': False, 'MCF10A_transfer': False,
        'new_model_LP_ODE_fit_calls': 0}
    checked = [0.]
    def guard():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        if time.monotonic()-started >= 120 or usage.ru_utime+usage.ru_stime >= 60 \
            or usage.ru_maxrss*1024 > LIMITS['RSS_bytes']: raise ScopeError('RUNTIME_LIMIT')
        if time.monotonic()-checked[0] >= 1:
            resources(plan); checked[0] = time.monotonic()
    try: report.update(inspect_sources(PRIVATE, guard=guard))
    except Exception as error:
        report.update(passed=False, failure=failure('EXPLORATION_FAILURE', error))
    finish_inventory(PRIVATE, report)
    try:
        authenticate(plan); verify_approvals(plan)
        require(digest(protocol) == expected_sha, 'PROTOCOL_CHANGED')
        report['all_input_pins_unchanged_after'] = True
        guard(); report['resources_after'] = resources(plan, extra=len(encoded(report)))
    except Exception as error:
        report.update(passed=False, final_check_failure=failure('FINAL_CHECK_FAILURE', error))
        report['failure'] = report.get('failure') or {'code': 'FINAL_CHECK_FAILURE'}
    report['elapsed_seconds'] = time.monotonic()-started
    report = bounded_result(report); payload = encoded(report)
    phase = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())
    require(phase+len(payload) <= PUBLIC_CAP, 'HARD_PUBLIC_PHASE_CAP')
    write_private(ROOT/RESULT, payload, RESULT_CAP)
    print(json.dumps({'passed': report['passed'], 'result_sha256': digest(ROOT/RESULT)}))
    return report['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    arguments = parser.parse_args()
    raise SystemExit(0 if run(ROOT/arguments.run, arguments.sha256) else 1)
