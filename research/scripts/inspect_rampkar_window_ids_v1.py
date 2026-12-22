"""Read-only selected-ID projector and literal-key census; no WindowMean getter."""
from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import runpy
import shutil
import sys
import time
import unittest
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
HELPER = 'scripts/inspect_hipsc_workbooks_v1.py'
HELPER_SHA = 'f1636617676592067b50ee98e11fdc55631ed5b10621906a4b5fd888a78146d3'
HEADER = ['ExpID', 'Channel', 'Facet', 'Group', 'XY', 'CellID', 'WindowMean']
FIELDS = HEADER[:6]
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
PHASE = 'rampkar_window_ids_v1'
POLICY = 'results/resource_budget_phase_v93.json'
SOURCE_PLAN = 'models/rampkar_window_headers_v1.json'
SOURCE_RESULT = 'results/rampkar_window_headers_v1.json'
SOURCE_REVIEW = 'results/rampkar_window_headers_saved_review_v1.json'
SOURCE_CLOSURE = 'results/rampkar_window_headers_preservation_v1.json'
EXPORT_RESULT = 'results/rampkar_retained_export_v1.json'
EXPORT_REVIEW = 'results/rampkar_retained_export_saved_review_v1.json'
EXPORT_CLOSURE = 'results/rampkar_retained_export_preservation_v1.json'
INDEPENDENT_HELPER = 'code_history/review_hipsc_workbooks_saved_v2.py'
FIXED_PINS = {POLICY: '23f28c50da88e91dc1836bb6f266a4df9873116faf4ddfb028343d170721984a',
    SOURCE_PLAN: 'c1ecaa4f6705d01a51d1f2456250d200093a7b526099ba4bb7157ef2e669a3be',
    SOURCE_RESULT: 'b6c0096be1a05b9a102531ec8bfaf841ead90f0a64a9231cb3599ffecb7d3955',
    SOURCE_REVIEW: 'a4b0fb19eb84039dc09c891bfbbb694b900af21531420f96beab1183de0efaa4',
    SOURCE_CLOSURE: 'edb0022db962c991768b7b88b3e11258b819bd55015c29006506078482d05135',
    EXPORT_RESULT: '1a031408867ba8005b341d0e9b5db24ddce628dc5e03ce5ca6e2ac2cbfa5bc7b',
    EXPORT_REVIEW: 'f0727cb1fd669d638c0b30f61185a5dcedd7a66ccab1df811126f6c6ef8012d5',
    EXPORT_CLOSURE: '4e145da387e94e59ea52ccdb483d63f9c2a3743dba7d88fbd7da9bfc68c78c01',
    HELPER: HELPER_SHA, INDEPENDENT_HELPER: '19870f27a31cc509e49ecf39f89997b3ac61828605a0c2ae7bc8ddc6e7a60de3'}
AUTHOR_FILES = ('scripts/inspect_rampkar_window_ids_v1.py', 'docs/RAMPKAR_WINDOW_IDS_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_rampkar_window_ids_root_v1.py'
SAVED_PRODUCER = 'code_history/review_rampkar_window_ids_saved_v1.py'
RESULT = 'results/rampkar_window_ids_v1.json'
FINAL = 'models/rampkar_window_ids_v1.json'
APPROVALS = ('results/rampkar_window_ids_root_review_v1.json', 'results/rampkar_window_ids_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER, 'models/rampkar_window_ids_draft_v1.json', FINAL,
    *APPROVALS, RESULT, 'results/rampkar_window_ids_saved_review_v1.json', 'results/rampkar_window_ids_preservation_v1.json')
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
SOURCE_PRIVATE = Path('/home/ubuntu/.cache/vhcell-rampkar-window-headers-v1')
SOURCE_FILES = {'window_stats.xlsx': {'bytes': 858766, 'sha256': 'd753525691a1549a89e554ceb6a046253ce46a9621402efa527985ce3b6808ad'},
    'exploration.json': {'bytes': 62347, 'sha256': '2d2a0ae0a12b204aa7d1c9b35d1e94c553126cc968d4d721bffa5d201648ce45'},
    'inventory.json': {'bytes': 2171, 'sha256': '58205ac0b11410007ac7f0052046ce9e7684de80bf1d6a5a12f8eb764b58f966'}}
PUBLIC_CAP, RESULT_CAP = 262144, 98304
LIMITS = {'CPU_seconds': 60, 'whole_wall_seconds': 120, 'RSS_bytes': 536870912,
    'prelaunch_MemAvailable_bytes': 7516192768, 'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}


def need(condition, code):
    if not condition: raise ValueError(code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def held_utilities():
    path = ROOT/HELPER
    need(path.resolve() == path and not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == HELPER_SHA, 'HELPER_PIN')
    return runpy.run_path(str(path), run_name='rampkar_ID_XML_utilities')


def project_ids(payload, expected_rows=22371):
    """Access values only in A:F; G is inspected solely for its header label."""
    helper = held_utilities()
    parts, _, _ = helper['package_parts'](payload, {'remaining': 67108864})
    workbook = helper['xml_root'](parts['xl/workbook.xml'], NS+'workbook')
    sheets = [node for node in workbook.findall(NS+'sheets/'+NS+'sheet') if node.get('name') == 'RawData']
    need(len(sheets) == 1, 'ONE_RAWDATA_SHEET')
    relations = helper['xml_root'](parts['xl/_rels/workbook.xml.rels'])
    matches = [node for node in relations if node.get('Id') == sheets[0].get(REL)]
    need(len(matches) == 1 and matches[0].get('TargetMode', 'Internal') != 'External'
        and helper['sheet_part'](matches[0].get('Target')) == 'xl/worksheets/sheet2.xml', 'RAWDATA_PART')
    strings, _ = helper['shared_strings'](parts.get('xl/sharedStrings.xml'))
    def selected_value(cell):
        kind = cell.get('t', 'n'); cached = cell.find(NS+'v')
        if kind == 'inlineStr':
            inline = cell.find(NS+'is')
            token = '' if inline is None else helper['displayed_text'](inline)
        else:
            token = None if cached is None else cached.text or ''
            if kind == 's' and token is not None:
                need(token.isascii() and token.isdecimal() and int(token) < len(strings), 'SHARED_STRING_INDEX')
                token = strings[int(token)]
        return token, kind, cell.find(NS+'f') is not None, cached is not None
    raw = helper['xml_bytes'](parts['xl/worksheets/sheet2.xml'])
    nodes = []; stored = 0; data_seen = False; dimension = None
    for event, node in ET.iterparse(io.BytesIO(raw), events=('start', 'end')):
        if event == 'start':
            nodes.append(node); tags = [item.tag for item in nodes]
            if len(nodes) == 1: need(node.tag == NS+'worksheet', 'WORKSHEET_ROOT')
            if node.tag == NS+'sheetData':
                need(tags == [NS+'worksheet', NS+'sheetData'] and not data_seen, 'DIRECT_SHEET_DATA'); data_seen = True
            if node.tag == NS+'row': need(tags == [NS+'worksheet', NS+'sheetData', NS+'row'], 'DIRECT_ROW')
            continue
        if len(nodes) == 2 and node.tag == NS+'dimension': dimension = node.get('ref')
        if node.tag == NS+'row':
            stored += 1
            need(stored <= expected_rows+1 and node.get('r') == str(stored), 'ROW_SEQUENCE')
            cells = {}; previous = 0
            for cell in node:
                need(cell.tag == NS+'c', 'ROW_CHILD')
                address = cell.get('r')
                if address is None: column = previous+1
                else:
                    match = re.fullmatch(r'([A-Z]+)([1-9][0-9]*)', address)
                    need(match is not None and int(match[2]) == stored, 'CELL_ADDRESS')
                    column = 0
                    for letter in match[1]: column = column*26+ord(letter)-64
                need(1 <= column <= 7 and column not in cells, 'COLUMN_DOMAIN_OR_DUPLICATE')
                cells[column] = cell; previous = column
            if stored == 1:
                need(set(cells) == set(range(1, 8)) and all(cells[i].find(NS+'f') is None for i in cells)
                    and [selected_value(cells[i])[0] for i in range(1, 8)] == HEADER, 'FULL_HEADER')
            else:
                row = {'row': stored, 'values': [], 'types': [], 'formula_mask': 0, 'cache_mask': 0}
                for index in range(6):
                    token, kind, formula, cache = selected_value(cells[index+1]) if index+1 in cells else (None, None, False, False)
                    row['values'].append(token); row['types'].append(kind)
                    row['formula_mask'] |= int(formula) << index; row['cache_mask'] |= int(cache) << index
                yield row
            nodes[-2].remove(node); node.clear()
        nodes.pop()
    need(data_seen and stored == expected_rows+1 and dimension == 'A1:G'+str(expected_rows+1), 'COMPLETE_RAWDATA_EOF')


def multiset_rows(counter):
    """Canonical bytes order heterogeneous literal keys without coercing them."""
    return [{'key': key, 'count': count} for key, count in sorted(counter.items(), key=lambda item: encoded(item[0]))]


def multiset_sha(counter):
    checksum = hashlib.sha256()
    for row in multiset_rows(counter): checksum.update(encoded(row))
    return checksum.hexdigest()


def summarize_ids(records):
    ordered = hashlib.sha256(); rows = invalid_rows = 0
    audits = {field: dict(missing_rows=0, blank_rows=0, formula_rows=0, unsupported_type_rows=0) for field in FIELDS}
    types = [Counter() for _ in FIELDS]; vocab = [Counter() for _ in range(4)]
    channels = defaultdict(Counter); complete = defaultdict(Counter); channel_invalid = Counter()
    all_keys = Counter(); content = Counter(); hierarchy = defaultdict(Counter); hierarchy_invalid = 0
    experiment_channel_XY = Counter()
    for row in records:
        rows += 1
        need(type(row) is dict and set(row) == {'row', 'values', 'types', 'formula_mask', 'cache_mask'}
            and type(row.get('row')) is int and row['row'] == rows+1 and rows <= 22371
            and len(row['values']) == len(row['types']) == 6
            and all(value is None or type(value) is str for value in row['values']+row['types'])
            and all(type(row[key]) is int and 0 <= row[key] < 64 for key in ('formula_mask', 'cache_mask')), 'ID_RECORD')
        ordered.update(encoded(row)); typed = tuple(zip(row['types'], row['values'])); bad = []
        for index, field in enumerate(FIELDS):
            kind, token = typed[index]; formula = bool(row['formula_mask'] & (1 << index))
            missing = kind is None or token is None; blank = token == ''
            unsupported = kind is not None and kind not in ('n', 'str', 's', 'inlineStr')
            for label, flag in (('missing_rows', missing), ('blank_rows', blank), ('formula_rows', formula), ('unsupported_type_rows', unsupported)):
                audits[field][label] += flag
            types[index][kind] += 1; bad.append(missing or blank or formula or unsupported)
            if index < 4: vocab[index][typed[index]] += 1
        invalid_rows += any(bad)
        channel = typed[1]; key = tuple(typed[index] for index in (0, 2, 3, 4, 5))
        channels[channel][key] += 1; all_keys[(channel, key)] += 1
        experiment_channel_XY[(typed[0], typed[1], typed[4])] += 1
        channel_invalid[channel] += any(bad)
        if not any(bad): complete[channel][key] += 1
        content[encoded({name: row[name] for name in ('values', 'types', 'formula_mask', 'cache_mask')})] += 1
        hierarchy[(typed[0], typed[4])][(typed[2], typed[3])] += 1
        hierarchy_invalid += any(bad[index] for index in (0, 2, 3, 4))
    need(len(channels) <= 32, 'CHANNEL_CENSUS_CAP')
    need(len(experiment_channel_XY) <= 512, 'EXPERIMENT_CHANNEL_XY_CAP')
    labels = sorted(channels, key=encoded); channel_reports = []; pairs = []
    for channel in labels:
        counts = channels[channel]
        channel_reports.append({'channel': channel, 'rows': sum(counts.values()), 'distinct_keys': len(counts),
            'invalid_identifier_rows': channel_invalid[channel], 'duplicate_keys': sum(n > 1 for n in counts.values()),
            'duplicate_excess_rows': sum(n-1 for n in counts.values()), 'all_keys_sha256': multiset_sha(counts)})
    for index, left in enumerate(labels):
        for right in labels[index+1:]:
            a, b = channels[left], channels[right]; shared = a.keys() & b.keys(); only_a = a.keys()-b.keys(); only_b = b.keys()-a.keys()
            pairs.append({'left': left, 'right': right, 'intersection_distinct_keys': len(shared),
                'left_only_distinct_keys': len(only_a), 'right_only_distinct_keys': len(only_b),
                'ambiguous_duplicate_shared_keys': sum(a[key] != 1 or b[key] != 1 for key in shared),
                'invalid_or_formula_shared_keys': sum(complete[left][key] != a[key] or complete[right][key] != b[key] for key in shared),
                'unique_complete_nonformula_keys': sum(a[key] == b[key] == complete[left][key] == complete[right][key] == 1 for key in shared),
                'intersection_sha256': multiset_sha(Counter({key: 1 for key in shared})),
                'left_only_sha256': multiset_sha(Counter({key: 1 for key in only_a})),
                'right_only_sha256': multiset_sha(Counter({key: 1 for key in only_b}))})
    for index, field in enumerate(FIELDS): audits[field]['type_counts'] = multiset_rows(types[index])
    hierarchy_counts = Counter({(key, condition): count for key, conditions in hierarchy.items() for condition, count in conditions.items()})
    return {'schema': 'rampkar_window_ids_core_v1', 'rows': rows, 'ordered_records_sha256': ordered.hexdigest(),
        'all_channel_key_multiset_sha256': multiset_sha(all_keys), 'invalid_identifier_rows': invalid_rows,
        'duplicate_selected_content_rows': sum(count-1 for count in content.values()), 'field_audit': audits,
        'vocabularies': {FIELDS[index]: {'counts': multiset_rows(vocab[index]), 'sha256': multiset_sha(vocab[index])} for index in range(4)},
        'observed_channel_count': len(labels), 'channels': channel_reports, 'channel_pairs': pairs,
        'ExpID_Channel_XY': {'counts': multiset_rows(experiment_channel_XY), 'sha256': multiset_sha(experiment_channel_XY)},
        'hierarchy': {'ExpID_XY_keys': len(hierarchy), 'conflicting_condition_keys': sum(len(conditions) > 1 for conditions in hierarchy.values()),
            'rows_in_conflicting_keys': sum(sum(conditions.values()) for conditions in hierarchy.values() if len(conditions) > 1),
            'incomplete_or_formula_rows': hierarchy_invalid, 'mapping_multiset_sha256': multiset_sha(hierarchy_counts)},
        'normalization_performed': False, 'biological_pairing_claimed': False, 'WindowMean_values_accessed': False}


def contract_digest(value): return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    def pairs(items):
        answer = {}
        for key, value in items:
            need(key not in answer, 'DUPLICATE_JSON_KEY'); answer[key] = value
        return answer
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def contracts():
    return {'schema': 'rampkar_window_ids_contract_v1', 'fixed_input_sha256': FIXED_PINS,
        'source_cache': {'path': str(SOURCE_PRIVATE), 'files': SOURCE_FILES},
        'source_sheet': {'name': 'RawData', 'part': 'xl/worksheets/sheet2.xml', 'dimension': 'A1:G22372',
            'header': HEADER, 'data_rows': 22371}, 'selected_fields': FIELDS, 'selected_columns_zero_based': list(range(6)),
        'record_fields': ['row', 'values', 'types', 'formula_mask', 'cache_mask'],
        'candidate_key_indices': [0, 2, 3, 4, 5], 'key_component': 'exact(type,literal_token)',
        'multiset_digest': 'SHA256 of canonical {key,count} newline records sorted by canonical encoded key bytes; sets use count1',
        'maximum_channels': 32, 'maximum_ExpID_Channel_XY_entries': 512,
        'original_parent_final_passed': False, 'original_parent_final_reason': 'RESULT_CAP',
        'export_result_parsed': False, 'caller_date_order_is_not_export_provenance': True,
        'WindowMean_values_accessed': False, 'normalization_performed': False,
        'biological_pairing_claimed': False, 'new_HTTP_model_LP_ODE_fit_calls': 0, 'new_private_bytes': 0}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': PUBLIC_CAP, 'maximum_result_bytes': RESULT_CAP,
        'independent_saved_review_maximum_bytes': 40960, 'result_path': RESULT, 'limits': LIMITS,
        'source_cache': {'path': str(SOURCE_PRIVATE), 'files': SOURCE_FILES}, 'new_private_bytes': 0, 'new_HTTP_requests': 0}


def require_plan(plan, frozen=True):
    need(all(plan.get(key) == value for key, value in profile_contract().items()) and plan.get('status') in ('DRAFT', 'FROZEN')
        and plan.get('phase_files') == list(PHASE_FILES) and set(plan.get('input_sha256', {})) == set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}', str(plan.get('metadata_contract_sha256', ''))) is not None, 'PLAN')
    if frozen: need(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'APPROVAL_NAMES')


def verify_public(pins):
    for name, checksum in pins.items():
        path = ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and path.is_file()
            and not path.is_symlink() and path.resolve() == path
            and re.fullmatch('[0-9a-f]{64}', str(checksum)) is not None and digest(path) == checksum, 'PUBLIC_PIN')


def authenticate(plan):
    """Follow only public identity maps; the large export remains opaque."""
    need(all(plan['input_sha256'].get(name) == value for name, value in FIXED_PINS.items()), 'FIXED_PINS')
    verify_public(plan['input_sha256'])
    for name in (SOURCE_CLOSURE, EXPORT_CLOSURE):
        closure = read(ROOT/name)
        need(closure.get('preservation_passed') is True and type(closure.get('entries')) is dict, 'PARENT_CLOSURE')
        verify_public({name: entry['sha256'] for name, entry in closure['entries'].items()})
        need(all((ROOT/name).stat().st_size == entry['bytes'] for name, entry in closure['entries'].items()), 'PARENT_BYTES')
    for name in (SOURCE_PLAN, 'models/rampkar_retained_export_v1.json'):
        parent_plan = read(ROOT/name)
        need(parent_plan['status'] == 'FROZEN', 'PARENT_FROZEN')
        verify_public(parent_plan['input_sha256']); verify_public(parent_plan['approval_sha256'])
        need(all(read(ROOT/name).get('passed') is True for name in parent_plan['approval_sha256']), 'PARENT_APPROVAL')
    parent, review = read(ROOT/SOURCE_RESULT), read(ROOT/SOURCE_REVIEW)
    need(parent.get('passed') is False and parent.get('failure', {}).get('code') == 'RESULT_CAP'
        and parent['protocol_sha256'] == FIXED_PINS[SOURCE_PLAN]
        and parent['private_journal']['path'] == str(SOURCE_PRIVATE)
        and parent['private_journal']['files'] == SOURCE_FILES
        and parent['source_identity']['matched'] is True, 'FAILED_PARENT_IDENTITY')
    need(review.get('passed') is True and review['source_stage_passed'] is False
        and review['protocol_sha256'] == FIXED_PINS[SOURCE_PLAN] and review['result_sha256'] == FIXED_PINS[SOURCE_RESULT]
        and all(review.get(key) is True for key in ('Git_blob_identity_matched', 'preview_replayed',
            'transport_replayed', 'all_private_bytes_modes_unchanged')), 'RETAINED_REPLAY')
    exported, export_review = read(ROOT/EXPORT_CLOSURE), read(ROOT/EXPORT_REVIEW)
    need(all(exported.get(key) is True for key in ('export_stage_passed', 'independent_replay_passed',
            'all_three_source_private_bytes_modes_unchanged', 'complete_retained_snapshot_unchanged',
            'full_key_cell_and_type_preservation'))
        and exported.get('projection_or_subset_selection') is False and exported.get('original_final_parent_passed') is False
        and export_review.get('passed') is True and export_review['result_sha256'] == FIXED_PINS[EXPORT_RESULT]
        and export_review['snapshot_sha256'] == SOURCE_FILES['exploration.json']['sha256'], 'OPAQUE_EXPORT_PROVENANCE')


def verify_approvals(plan):
    verify_public(plan['approval_sha256'])
    need(all(read(ROOT/name).get('passed') is True for name in plan['approval_sha256']), 'APPROVAL')


def source_snapshot():
    """Authenticate all three retained files before interpreting any selected IDs."""
    state = SOURCE_PRIVATE.lstat()
    need(SOURCE_PRIVATE.is_dir() and not SOURCE_PRIVATE.is_symlink() and SOURCE_PRIVATE.resolve() == SOURCE_PRIVATE
        and state.st_uid == os.getuid() and state.st_mode & 0o777 == 0o700
        and {path.name for path in SOURCE_PRIVATE.iterdir()} == set(SOURCE_FILES), 'SOURCE_DIRECTORY')
    for name, expected in SOURCE_FILES.items():
        path = SOURCE_PRIVATE/name; state = path.lstat()
        need(path.is_file() and not path.is_symlink() and path.resolve() == path and state.st_nlink == 1
            and state.st_uid == os.getuid() and state.st_mode & 0o777 == 0o600
            and state.st_size == expected['bytes'] and digest(path) == expected['sha256'], 'SOURCE_FILE')
    return SOURCE_FILES


def resources(plan, extra=0, prelaunch=False):
    need(digest(ROOT/POLICY) == FIXED_PINS[POLICY], 'POLICY_PIN')
    policy = read(ROOT/POLICY)
    phase = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = PUBLIC_CAP-phase+sum(row['remaining_bytes'] for name, row in policy['open_phases'].items()
        if name != PHASE)+policy['reserved_future_output_bytes']
    private_reserve = sum(policy['new_private_caches'].values())
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(0 <= phase <= PUBLIC_CAP and project+future < policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-extra-future-private_reserve >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime < LIMITS['CPU_seconds'], 'RESOURCES')
    return {'phase_bytes': phase, 'project_with_reserves_bytes': project+future,
        'new_private_reserve_bytes': private_reserve, 'MemAvailable_bytes': memory}


def failure(code, error):
    return {'code': code, 'type': type(error).__name__, 'message': str(error)[:256]}


def retain_failure(report, field, code, error):
    report[field] = failure(code, error)
    report['failure'] = report['failure'] or report[field]
    report['passed'] = False


def bounded_result(report):
    if len(encoded(report)) <= RESULT_CAP: return report
    # Suppress the entire summary, never one convenient channel or vocabulary.
    compact = {**report, 'passed': False, 'failure': {'code': 'RESULT_CAP'}, 'summary': None,
        'public_summary_omitted': True, 'complete_candidate_bytes': len(encoded(report)),
        'complete_candidate_sha256': contract_digest(report)}
    need(len(encoded(compact)) <= RESULT_CAP, 'BOUNDED_RESULT_CAP')
    return compact


def run(protocol, expected_sha):
    start = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    path = Path(protocol)
    need(path == ROOT/FINAL and re.fullmatch('[0-9a-f]{64}', expected_sha) is not None
        and not path.is_symlink() and digest(path) == expected_sha, 'FROZEN_PROTOCOL')
    plan = read(path); require_plan(plan); authenticate(plan); verify_approvals(plan)
    need(contract_digest(contracts()) == plan['metadata_contract_sha256'], 'METADATA_CONTRACT')
    need(not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'EXCLUSIVE_RESULT')
    report = {'schema': 'rampkar_window_ids_result_v1', 'passed': False, 'failure': None,
        'protocol_sha256': expected_sha, 'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'metadata_contract_sha256': plan['metadata_contract_sha256'], 'census_completed': False, 'summary': None,
        'complete_summary_sha256': None, 'ordered_records_sha256': None, 'all_channel_key_multiset_sha256': None,
        'source_files_sha256': SOURCE_FILES, 'all_input_pins_unchanged_after': False,
        'all_source_files_unchanged_before_after': False, 'original_parent_final_passed': False,
        'original_parent_final_reason': 'RESULT_CAP', 'WindowMean_values_accessed': False,
        'normalization_performed': False, 'biological_pairing_claimed': False,
        'new_HTTP_model_LP_ODE_fit_calls': 0, 'new_private_bytes': 0}
    source_checked = False
    try:
        report['resources_before'] = resources(plan, prelaunch=True)
        source_snapshot(); source_checked = True
        payload = (SOURCE_PRIVATE/'window_stats.xlsx').read_bytes()
        need(len(payload) == SOURCE_FILES['window_stats.xlsx']['bytes']
            and hashlib.sha256(payload).hexdigest() == SOURCE_FILES['window_stats.xlsx']['sha256'], 'RAM_SOURCE_BINDING')
        summary = summarize_ids(project_ids(payload))
        need(summary['rows'] == 22371, 'COMPLETE_CENSUS')
        report.update(passed=True, census_completed=True, summary=summary, complete_summary_sha256=contract_digest(summary),
            ordered_records_sha256=summary['ordered_records_sha256'],
            all_channel_key_multiset_sha256=summary['all_channel_key_multiset_sha256'])
    except Exception as error:
        report.update(passed=False, failure=failure('ID_CENSUS_FAILURE', error))
    try:
        source_snapshot()
        report['all_source_files_unchanged_before_after'] = source_checked
    except Exception as error:
        retain_failure(report, 'source_preservation_failure', 'SOURCE_PRESERVATION_FAILURE', error)
    try:
        need(digest(path) == expected_sha, 'PROTOCOL_CHANGED'); authenticate(plan); verify_approvals(plan)
        report['all_input_pins_unchanged_after'] = True
        report['resources_after'] = resources(plan)
        need(time.monotonic()-start < LIMITS['whole_wall_seconds'], 'WALL_LIMIT')
    except Exception as error:
        retain_failure(report, 'final_check_failure', 'FINAL_CHECK_FAILURE', error)
    report['elapsed_wall_seconds'] = time.monotonic()-start
    report = bounded_result(report)
    try: resources(plan, extra=len(encoded(report)))
    except Exception as error:
        retain_failure(report, 'final_check_failure', 'FINAL_CHECK_FAILURE', error)
    payload = encoded(bounded_result(report))
    descriptor = os.open(ROOT/RESULT, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        need(stream.write(payload) == len(payload), 'SHORT_RESULT_WRITE'); stream.flush(); os.fsync(stream.fileno())
    return report['passed']


class Manufactured(unittest.TestCase):
    @staticmethod
    def row(number, channel, cell='1', xy='1', experiment='Exp1', group='Glucose17mM'):
        return {'row': number, 'values': [experiment, channel, 'Oligo0.05uM', group, xy, cell],
            'types': ['inlineStr']*6, 'formula_mask': 0, 'cache_mask': 0}

    @staticmethod
    def workbook():
        ns = NS[1:-1]; rel = REL[1:].split('}')[0]
        header = ''.join('<c r="'+chr(65+i)+'1" t="inlineStr"><is><t>'+name+'</t></is></c>' for i, name in enumerate(HEADER))
        first = '<c r="A2" t="inlineStr"><is><t>Exp1</t></is></c><c r="B2" t="str"><v>RAMPKAR2</v></c>'
        first += '<c r="C2" t="inlineStr"><is><t>Oligo0.05uM</t></is></c><c r="D2" t="str"><v>Glucose17mM</v></c>'
        first += '<c r="E2" t="n"><v>027</v></c><c r="F2" t="n"><f>DO_NOT_EVALUATE()</f><v>007</v></c>'
        # This is well-formed XML but an invalid shared-string index. A G-value
        # lookup would fail, so successful ID projection demonstrates selection.
        first += '<c r="G2" t="s"><v>WINDOW_MEAN_MUST_NOT_BE_LOOKED_UP</v></c>'
        second = '<c r="A3" t="str"><v>Exp1</v></c><c r="B3" t="str"><v>PERCEVAL</v></c>'
        second += '<c r="G3" t="s"><v>ANOTHER_CLOSED_VALUE</v></c>'
        parts = {'[Content_Types].xml': '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
            'xl/workbook.xml': '<workbook xmlns="'+ns+'" xmlns:r="'+rel+'"><sheets><sheet name="RawData" sheetId="2" r:id="raw"/></sheets></workbook>',
            'xl/_rels/workbook.xml.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="raw" Target="worksheets/sheet2.xml"/></Relationships>',
            'xl/worksheets/sheet2.xml': '<worksheet xmlns="'+ns+'"><dimension ref="A1:G3"/><sheetData><row r="1">'+header+'</row><row r="2">'+first+'</row><row r="3">'+second+'</row></sheetData></worksheet>'}
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            for name, text in parts.items(): archive.writestr(name, text)
        return stream.getvalue()

    def test_selected_six_typed_fields_never_access_WindowMean_values(self):
        rows = list(project_ids(self.workbook(), expected_rows=2))
        self.assertEqual(rows[0]['values'], ['Exp1', 'RAMPKAR2', 'Oligo0.05uM', 'Glucose17mM', '027', '007'])
        self.assertEqual(rows[0]['types'], ['inlineStr', 'str', 'inlineStr', 'str', 'n', 'n'])
        self.assertEqual(rows[0]['formula_mask'], 32)
        self.assertEqual(rows[0]['cache_mask'], 58)
        self.assertEqual(rows[1]['values'][2:], [None]*4)
        self.assertNotIn(b'WINDOW_MEAN', b''.join(encoded(row) for row in rows))
        with self.assertRaises(ValueError): list(project_ids(self.workbook(), expected_rows=3))
        self.assertEqual(profile_contract()['new_private_bytes'], 0)
        plan = {**profile_contract(), 'status': 'DRAFT', 'phase_files': list(PHASE_FILES),
            'input_sha256': dict.fromkeys(INPUTS, '0'*64), 'metadata_contract_sha256': '0'*64}
        require_plan(plan, frozen=False)

    def test_every_channel_duplicates_and_missing_keys_remain_accounted(self):
        rows = [self.row(2, 'RAMPKAR2'), self.row(3, 'RAMPKAR2'), self.row(4, 'PERCEVAL'),
            self.row(5, 'EXTRA', cell='2'), self.row(6, 'RAMPKAR2', cell='2'),
            self.row(7, 'PERCEVAL', cell='2'), self.row(8, 'RAMPKAR2', cell=None), self.row(9, 'PERCEVAL', cell=None)]
        report = summarize_ids(rows)
        self.assertEqual((report['rows'], report['observed_channel_count']), (8, 3))
        self.assertEqual(report['invalid_identifier_rows'], 2)
        self.assertEqual(report['field_audit']['CellID']['missing_rows'], 2)
        pair = next(item for item in report['channel_pairs'] if {tuple(item['left']), tuple(item['right'])} ==
            {('inlineStr', 'RAMPKAR2'), ('inlineStr', 'PERCEVAL')})
        self.assertEqual(pair['intersection_distinct_keys'], 3)
        self.assertEqual(pair['ambiguous_duplicate_shared_keys'], 1)
        self.assertEqual(pair['invalid_or_formula_shared_keys'], 1)
        self.assertEqual(pair['unique_complete_nonformula_keys'], 1)
        self.assertEqual(report['ordered_records_sha256'], hashlib.sha256(b''.join(encoded(row) for row in rows)).hexdigest())
        self.assertFalse(report['biological_pairing_claimed'])
        large = {**report, 'vocabularies': {'synthetic': 'x'*(RESULT_CAP+1000)}}
        candidate = {'passed': True, 'failure': None, 'census_completed': True, 'summary': large,
            'complete_summary_sha256': hashlib.sha256(encoded(large)).hexdigest(),
            'ordered_records_sha256': report['ordered_records_sha256'],
            'all_channel_key_multiset_sha256': report['all_channel_key_multiset_sha256']}
        bounded = bounded_result(candidate)
        self.assertFalse(bounded['passed']); self.assertIsNone(bounded['summary'])
        self.assertEqual(bounded['failure']['code'], 'RESULT_CAP')
        self.assertEqual(bounded['complete_summary_sha256'], candidate['complete_summary_sha256'])
        self.assertIs(candidate['summary'], large)
        late = {'passed': True, 'failure': None}
        retain_failure(late, 'final_check_failure', 'FINAL_CHECK_FAILURE', ValueError('late resource guard'))
        self.assertFalse(late['passed']); self.assertEqual(late['failure']['code'], 'FINAL_CHECK_FAILURE')
        first = late['failure']
        retain_failure(late, 'source_preservation_failure', 'SOURCE_PRESERVATION_FAILURE', ValueError('changed source'))
        self.assertIs(late['failure'], first)
        self.assertEqual(late['source_preservation_failure']['code'], 'SOURCE_PRESERVATION_FAILURE')

    def test_typed_keys_keep_Exp_XY_and_hierarchy_conflicts_distinct(self):
        rows = [self.row(2, 'A', group='G1'), self.row(3, 'B', group='G2'),
            self.row(4, 'B', experiment='Exp2', group='G1'), self.row(5, 'B', xy='2', group='G1'),
            self.row(6, 'B', group='G1'), self.row(7, 'A', xy='3', group='G1')]
        rows[0]['types'][4] = rows[1]['types'][4] = rows[2]['types'][4] = rows[3]['types'][4] = 'n'
        rows[4]['types'][4] = 'str'
        rows[5]['types'][4] = 'n'
        report = summarize_ids(rows)
        self.assertEqual(report['channel_pairs'][0]['intersection_distinct_keys'], 0)
        self.assertEqual(report['hierarchy']['ExpID_XY_keys'], 5)
        self.assertEqual(report['hierarchy']['conflicting_condition_keys'], 1)
        self.assertFalse(report['normalization_performed'])
        table = report['ExpID_Channel_XY']['counts']
        populations = {channel: {tuple(item['key'][2]) for item in table if item['key'][0][1] == 'Exp1'
            and item['key'][1][1] == channel} for channel in ('A', 'B')}
        self.assertEqual(populations['A']-populations['B'], {('n', '3')})
        self.assertEqual(populations['B']-populations['A'], {('n', '2'), ('str', '1')})
        with self.assertRaises(ValueError):
            summarize_ids([self.row(i+2, 'A', xy=str(i)) for i in range(513)])


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    else:
        need(len(sys.argv) == 3, 'Use PROTOCOL_PATH SHA256 or --self-test')
        raise SystemExit(0 if run(Path(sys.argv[1]).absolute(), sys.argv[2]) else 1)
