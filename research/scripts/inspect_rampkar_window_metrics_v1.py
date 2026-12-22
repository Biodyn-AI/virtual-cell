"""Descriptive export-metric audit; no calibrated or physical reporter inference."""
from collections import Counter, defaultdict
from fractions import Fraction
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
ID_HELPER = 'scripts/inspect_rampkar_window_ids_v1.py'
ID_HELPER_SHA = '55d6ec77b10e193588580b302798cfce8764b7d5b8f12d3f2d9dc7b593a02b26'
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
HEADER = ['ExpID', 'Channel', 'Facet', 'Group', 'XY', 'CellID', 'WindowMean']
ISSUES = ('missing', 'blank', 'formula', 'unsupported_type', 'decimal_grammar', 'literal_byte_bound', 'exponent_bound')
PHASE = 'rampkar_window_metrics_v1'
POLICY = 'results/resource_budget_phase_v95.json'
ID_PLAN = 'models/rampkar_window_ids_v1.json'
ID_RESULT = 'results/rampkar_window_ids_v1.json'
ID_REVIEW = 'results/rampkar_window_ids_saved_review_v1.json'
ID_CLOSURE = 'results/rampkar_window_ids_preservation_v1.json'
ID_REVIEWER = 'code_history/review_rampkar_window_ids_saved_v1.py'
FIXED = {POLICY: '184b9d5095515f1b78e9673a8f34da9dc5dcc9c506cbabd1d0dc9f9f387de95d',
    ID_PLAN: '8de0ef2526bff53e76bc4e606c5dbe63dc9da53ec8584383363ba7ab752b392a',
    ID_RESULT: '61df6644ed0f39ea18351982118e815f4438b1c265e5e5654f74e424bebc1587',
    ID_REVIEW: '688a06ad47c6e1f4a9e02af0085de818b4a6790d4b0972da897ecbdccc6e0715',
    ID_CLOSURE: '1e67477be2f094b48fb1e7555dbdbd2293e4deb137409a95ecaf1fc2cfd03753',
    ID_HELPER: ID_HELPER_SHA, ID_REVIEWER: '767580a844a89b9eb0b30372b4cea1c5583050b2029967efe2faeb60972720b3'}
AUTHOR_FILES = ('scripts/inspect_rampkar_window_metrics_v1.py', 'docs/RAMPKAR_WINDOW_METRICS_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_rampkar_window_metrics_root_v1.py'
SAVED_PRODUCER = 'code_history/review_rampkar_window_metrics_saved_v1.py'
FINAL = 'models/rampkar_window_metrics_v1.json'
RESULT = 'results/rampkar_window_metrics_v1.json'
APPROVALS = ('results/rampkar_window_metrics_root_review_v1.json', 'results/rampkar_window_metrics_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER, 'models/rampkar_window_metrics_draft_v1.json', FINAL,
    *APPROVALS, RESULT, 'results/rampkar_window_metrics_saved_review_v1.json', 'results/rampkar_window_metrics_preservation_v1.json')
INPUTS = (*FIXED, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
PUBLIC_CAP, RESULT_CAP = 262144, 131072
SOURCE_PRIVATE = Path('/home/ubuntu/.cache/vhcell-rampkar-window-headers-v1')
SOURCE_FILES = {'window_stats.xlsx': {'bytes': 858766, 'sha256': 'd753525691a1549a89e554ceb6a046253ce46a9621402efa527985ce3b6808ad'},
    'exploration.json': {'bytes': 62347, 'sha256': '2d2a0ae0a12b204aa7d1c9b35d1e94c553126cc968d4d721bffa5d201648ce45'},
    'inventory.json': {'bytes': 2171, 'sha256': '58205ac0b11410007ac7f0052046ce9e7684de80bf1d6a5a12f8eb764b58f966'}}
LIMITS = {'CPU_seconds': 60, 'whole_wall_seconds': 120, 'RSS_bytes': 536870912,
    'prelaunch_MemAvailable_bytes': 7516192768, 'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}


def need(condition, code):
    if not condition: raise ValueError(code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def id_utilities():
    path = ROOT/ID_HELPER
    need(path.resolve() == path and not path.is_symlink()
        and hashlib.sha256(path.read_bytes()).hexdigest() == ID_HELPER_SHA, 'ID_HELPER_PIN')
    return runpy.run_path(str(path), run_name='held_ID_functions_for_metric_audit')


def parse_metric(token, kind, formula):
    """Exact signed decimal literals, with no trimming or formula promotion."""
    need(token is None or type(token) is str, 'METRIC_LITERAL_TYPE')
    issues = []
    if kind is None or token is None: issues.append('missing')
    if token == '': issues.append('blank')
    if formula: issues.append('formula')
    if kind is not None and kind not in ('n', 'str', 's', 'inlineStr'): issues.append('unsupported_type')
    if type(token) is str and token:
        if len(token.encode('utf-8')) > 128: issues.append('literal_byte_bound')
        else:
            match = re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?', token, flags=re.ASCII)
            if match is None: issues.append('decimal_grammar')
            elif abs(int(match[1] or '0')) > 100: issues.append('exponent_bound')
    return (None, issues) if issues else (Fraction(token), [])


def project_metrics(payload, expected_rows=22371):
    """Read seven literal fields only after the caller's complete A:F prepass."""
    helper = id_utilities()['held_utilities']()
    parts, _, _ = helper['package_parts'](payload, {'remaining': 67108864})
    workbook = helper['xml_root'](parts['xl/workbook.xml'], NS+'workbook')
    sheets = [node for node in workbook.findall(NS+'sheets/'+NS+'sheet') if node.get('name') == 'RawData']
    need(len(sheets) == 1, 'ONE_RAWDATA_SHEET')
    relations = helper['xml_root'](parts['xl/_rels/workbook.xml.rels'])
    matches = [node for node in relations if node.get('Id') == sheets[0].get(REL)]
    need(len(matches) == 1 and matches[0].get('TargetMode', 'Internal') != 'External'
        and helper['sheet_part'](matches[0].get('Target')) == 'xl/worksheets/sheet2.xml', 'RAWDATA_PART')
    strings, _ = helper['shared_strings'](parts.get('xl/sharedStrings.xml'))
    def value(cell):
        kind = cell.get('t', 'n'); cached = cell.find(NS+'v')
        if kind == 'inlineStr':
            inline = cell.find(NS+'is'); token = '' if inline is None else helper['displayed_text'](inline)
        else:
            token = None if cached is None else cached.text or ''
            if kind == 's' and token is not None:
                need(token.isascii() and token.isdecimal() and int(token) < len(strings), 'SHARED_STRING_INDEX')
                token = strings[int(token)]
        return token, kind, cell.find(NS+'f') is not None, cached is not None
    stack = []; stored = 0; seen_data = False; dimension = None
    for event, node in ET.iterparse(io.BytesIO(helper['xml_bytes'](parts['xl/worksheets/sheet2.xml'])), events=('start', 'end')):
        if event == 'start':
            stack.append(node); tags = [item.tag for item in stack]
            if len(stack) == 1: need(node.tag == NS+'worksheet', 'WORKSHEET_ROOT')
            if node.tag == NS+'sheetData':
                need(tags == [NS+'worksheet', NS+'sheetData'] and not seen_data, 'DIRECT_SHEET_DATA'); seen_data = True
            if node.tag == NS+'row': need(tags == [NS+'worksheet', NS+'sheetData', NS+'row'], 'DIRECT_ROW')
            continue
        if len(stack) == 2 and node.tag == NS+'dimension': dimension = node.get('ref')
        if node.tag == NS+'row':
            stored += 1; need(stored <= expected_rows+1 and node.get('r') == str(stored), 'ROW_SEQUENCE')
            cells = {}; previous = 0
            for cell in node:
                need(cell.tag == NS+'c', 'ROW_CHILD'); address = cell.get('r')
                if address is None: column = previous+1
                else:
                    match = re.fullmatch(r'([A-Z]+)([1-9][0-9]*)', address)
                    need(match is not None and int(match[2]) == stored, 'CELL_ADDRESS'); column = 0
                    for letter in match[1]: column = column*26+ord(letter)-64
                need(1 <= column <= 7 and column not in cells, 'COLUMN_DOMAIN_OR_DUPLICATE')
                cells[column] = cell; previous = column
            if stored == 1:
                need(set(cells) == set(range(1, 8)) and all(cells[i].find(NS+'f') is None for i in cells)
                    and [value(cells[i])[0] for i in range(1, 8)] == HEADER, 'FULL_HEADER')
            else:
                row = {'row': stored, 'values': [], 'types': [], 'formula_mask': 0, 'cache_mask': 0}
                for index in range(7):
                    token, kind, formula, cache = value(cells[index+1]) if index+1 in cells else (None, None, False, False)
                    row['values'].append(token); row['types'].append(kind)
                    row['formula_mask'] |= int(formula) << index; row['cache_mask'] |= int(cache) << index
                yield row
            stack[-2].remove(node); node.clear()
        stack.pop()
    need(seen_data and stored == expected_rows+1 and dimension == 'A1:G'+str(expected_rows+1), 'COMPLETE_RAWDATA_EOF')


def metric_statistics(entries, include_mean=True):
    entries = list(entries); values = [number for _, number, _ in entries if number is not None]
    issue_counts = Counter(issue for _, _, issues in entries for issue in issues)
    kinds = Counter(row['types'][6] for row, _, _ in entries)
    report = {'rows': len(entries), 'valid_rows': len(values), 'issue_counts': dict(issue_counts),
        'type_counts': [{'type': kind, 'rows': kinds[kind]} for kind in sorted(kinds, key=encoded)],
        'cached_rows': sum(bool(row['cache_mask'] & 64) for row, _, _ in entries),
        'negative_rows': sum(value < 0 for value in values), 'zero_rows': sum(value == 0 for value in values),
        'positive_rows': sum(value > 0 for value in values),
        'mean': str(sum(values, Fraction())/len(values)) if include_mean and values and len(values) == len(entries) else None}
    if not include_mean: report['mean_undefined_reason'] = 'across_channel_mean_not_defined'
    return report


def audit_metrics(records, expected_ids):
    records = list(records)
    for index, row in enumerate(records, 2):
        need(type(row) is dict and set(row) == {'row', 'values', 'types', 'formula_mask', 'cache_mask'}
            and type(row['row']) is int and row['row'] == index and index <= 22372
            and type(row['values']) is list and type(row['types']) is list and len(row['values']) == len(row['types']) == 7
            and all(value is None or type(value) is str for value in row['values']+row['types'])
            and all(type(row[name]) is int and 0 <= row[name] < 128 for name in ('formula_mask', 'cache_mask')), 'METRIC_RECORD')
    old = id_utilities()
    selected = [{'row': row['row'], 'values': row['values'][:6], 'types': row['types'][:6],
        'formula_mask': row['formula_mask'] & 63, 'cache_mask': row['cache_mask'] & 63} for row in records]
    need(encoded(old['summarize_ids'](selected)) == encoded(expected_ids), 'FROZEN_ID_SUMMARY')
    populations = defaultdict(dict)
    for row in records:
        typed = tuple(zip(row['types'][:6], row['values'][:6]))
        key = tuple(typed[index] for index in (0, 2, 3, 4, 5)); channel = typed[1]
        need(key not in populations[channel], 'DUPLICATE_FROZEN_KEY'); populations[channel][key] = row
    labels = {channel[1]: channel for channel in populations}
    need(set(labels) == {'PERCEVAL', 'RAMPKAR2'} and len(populations) == 2, 'FROZEN_TWO_CHANNELS')
    left, right = populations[labels['PERCEVAL']], populations[labels['RAMPKAR2']]
    shared = left.keys() & right.keys()
    intersection = old['multiset_sha'](Counter({key: 1 for key in shared}))
    expected_pair = expected_ids['channel_pairs'][0]
    need(len(shared) == len(left) == expected_pair['unique_complete_nonformula_keys']
        == expected_pair['intersection_distinct_keys'] and intersection == expected_pair['intersection_sha256'], 'FROZEN_PAIR_MEMBERSHIP')
    # Identity membership is complete before the first numeric conversion.
    entries = {}; strata = defaultdict(list); unmatched_rows = []; ordered = hashlib.sha256()
    for row in records:
        ordered.update(encoded(row)); number, issues = parse_metric(row['values'][6], row['types'][6], bool(row['formula_mask'] & 64))
        entry = (row, number, issues); entries[row['row']] = entry
        typed = tuple(zip(row['types'][:6], row['values'][:6]))
        key = tuple(typed[index] for index in (0, 2, 3, 4, 5))
        group = tuple(typed[index] for index in (0, 2, 3, 1))
        strata[('all', group)].append(entry)
        if key not in shared:
            strata[('unmatched', group)].append(entry); unmatched_rows.append((key, row))
    paired = defaultdict(list); paired_digest = hashlib.sha256()
    for key in sorted(shared, key=encoded):
        a, b = left[key], right[key]
        paired_digest.update(encoded({'key': key, 'PERCEVAL': a, 'RAMPKAR2': b}))
        paired[key[:3]].append((entries[a['row']][1], entries[b['row']][1]))
    pairs = []
    for key in sorted(paired, key=encoded):
        values = paired[key]; deficient = sum(a is None or b is None for a, b in values)
        moments = dict.fromkeys(('mean_PERCEVAL', 'mean_RAMPKAR2', 'population_variance_PERCEVAL',
            'population_variance_RAMPKAR2', 'population_covariance'))
        if not deficient:
            mean_a = sum((a for a, _ in values), Fraction())/len(values)
            mean_b = sum((b for _, b in values), Fraction())/len(values)
            moments.update(mean_PERCEVAL=str(mean_a), mean_RAMPKAR2=str(mean_b),
                population_variance_PERCEVAL=str(sum(((a-mean_a)**2 for a, _ in values), Fraction())/len(values)),
                population_variance_RAMPKAR2=str(sum(((b-mean_b)**2 for _, b in values), Fraction())/len(values)),
                population_covariance=str(sum(((a-mean_a)*(b-mean_b) for a, b in values), Fraction())/len(values)))
        pairs.append({'key': key, 'pairs': len(values), 'deficient_pairs': deficient, **moments})
    unmatched_digest = hashlib.sha256()
    for _, row in sorted(unmatched_rows, key=lambda item: encoded(item[0])): unmatched_digest.update(encoded(row))
    return {'schema': 'rampkar_window_metrics_core_v1', 'rows': len(records),
        'id_ordered_records_sha256': expected_ids['ordered_records_sha256'],
        'all_channel_key_multiset_sha256': expected_ids['all_channel_key_multiset_sha256'],
        'ordered_metric_records_sha256': ordered.hexdigest(), 'candidate_pair_count': len(shared),
        'candidate_intersection_sha256': intersection, 'all_paired_records_sha256': paired_digest.hexdigest(),
        'all_unmatched_records_sha256': unmatched_digest.hexdigest(), 'unmatched_rows': len(unmatched_rows),
        'quality': metric_statistics(entries.values(), include_mean=False),
        'strata': [{'population': population, 'key': key, 'statistics': metric_statistics(strata[(population, key)])}
            for population, key in sorted(strata, key=encoded)], 'pairs': pairs,
        'normalization_performed': False, 'physical_pairing_claimed': False, 'fitting_performed': False}


def metrics_from_workbook(payload, expected_ids, expected_rows=22371):
    old = id_utilities()
    ids = old['summarize_ids'](old['project_ids'](payload, expected_rows=expected_rows))
    need(encoded(ids) == encoded(expected_ids), 'FROZEN_ID_SUMMARY')
    return audit_metrics(project_metrics(payload, expected_rows=expected_rows), expected_ids)


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def contract_digest(value): return hashlib.sha256(encoded(value)).hexdigest()


def read(path): return id_utilities()['read'](path)


def contracts():
    return {'schema': PHASE+'_contract', 'fixed_input_sha256': FIXED,
        'source_cache': {'path': str(SOURCE_PRIVATE), 'files': SOURCE_FILES},
        'sheet': {'name': 'RawData', 'part': 'xl/worksheets/sheet2.xml', 'dimension': 'A1:G22372',
            'header': HEADER, 'data_rows': 22371}, 'selected_columns_zero_based': list(range(7)),
        'complete_A_to_F_frozen_summary_before_G_getter': True,
        'candidate_pairs': 5944, 'unmatched_RAMPKAR2_rows': 10483,
        'candidate_intersection_sha256': 'af83001c0094a316dd69146933c990ccf2936dd2b212ae9e025b7dfaa9976cb0',
        'G_literal': {'types': ['n', 'str', 's', 'inlineStr'], 'maximum_UTF8_bytes': 128,
            'maximum_absolute_explicit_exponent': 100, 'ASCII_signed_decimal_exponent': True,
            'formula_cache_promoted': False, 'issues': list(ISSUES)},
        'strata': ['ExpID', 'Facet', 'Group', 'Channel'], 'pair_strata': ['ExpID', 'Facet', 'Group'],
        'moments': 'exact Fraction strings; population denominator N; null whole-stratum moments on deficiency',
        'normalization_performed': False, 'physical_pairing_claimed': False, 'fitting_performed': False,
        'new_HTTP_model_LP_ODE_calls': 0, 'new_private_bytes': 0, 'original_parent_final_passed': False}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': PUBLIC_CAP, 'maximum_result_bytes': RESULT_CAP,
        'independent_saved_review_maximum_bytes': 40960, 'result_path': RESULT, 'limits': LIMITS,
        'source_cache': {'path': str(SOURCE_PRIVATE), 'files': SOURCE_FILES}, 'new_private_bytes': 0, 'new_HTTP_requests': 0}


def require_plan(plan, frozen=True):
    need(all(plan.get(key) == value for key, value in profile_contract().items()) and plan.get('status') in ('DRAFT', 'FROZEN')
        and plan.get('phase_files') == list(PHASE_FILES) and set(plan.get('input_sha256', {})) == set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}', str(plan.get('metadata_contract_sha256', ''))) is not None, 'PLAN')
    if frozen: need(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'APPROVAL_NAMES')


def authenticate(plan):
    old = id_utilities()
    need(all(plan['input_sha256'].get(name) == value for name, value in FIXED.items()), 'FIXED_PINS')
    old['verify_public'](plan['input_sha256'])
    closure = read(ROOT/ID_CLOSURE)
    need(closure.get('preservation_passed') is True and closure.get('source_stage_passed') is True
        and closure.get('independent_replay_passed') is True and type(closure.get('entries')) is dict, 'ID_CLOSURE')
    old['verify_public']({name: entry['sha256'] for name, entry in closure['entries'].items()})
    need(all((ROOT/name).stat().st_size == entry['bytes'] for name, entry in closure['entries'].items()), 'ID_CLOSURE_BYTES')
    prior = read(ROOT/ID_PLAN); old['require_plan'](prior); old['authenticate'](prior); old['verify_approvals'](prior)
    saved, review = read(ROOT/ID_RESULT), read(ROOT/ID_REVIEW)
    need(saved.get('passed') is True and saved.get('census_completed') is True and review.get('passed') is True
        and saved.get('protocol_sha256') == review.get('protocol_sha256') == FIXED[ID_PLAN]
        and review.get('result_sha256') == FIXED[ID_RESULT]
        and saved.get('complete_summary_sha256') == review.get('complete_summary_sha256') == contract_digest(saved['summary'])
        and saved['source_files_sha256'] == SOURCE_FILES
        and saved['summary']['rows'] == 22371 and review.get('rows_replayed') == 22371
        and saved['summary']['channel_pairs'][0]['unique_complete_nonformula_keys'] == 5944
        and saved['summary']['channel_pairs'][0]['intersection_sha256'] == contracts()['candidate_intersection_sha256']
        and all(saved.get(key) is True for key in ('all_input_pins_unchanged_after', 'all_source_files_unchanged_before_after')),
        'ACCEPTED_ID_POPULATION')


def verify_approvals(plan):
    id_utilities()['verify_public'](plan['approval_sha256'])
    need(all(read(ROOT/name).get('passed') is True for name in plan['approval_sha256']), 'APPROVAL')


def resources(plan, extra=0, prelaunch=False):
    need(digest(ROOT/POLICY) == FIXED[POLICY], 'POLICY_PIN'); policy = read(ROOT/POLICY)
    phase = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    reserve = PUBLIC_CAP-phase+sum(row['remaining_bytes'] for name, row in policy['open_phases'].items()
        if name != PHASE)+policy['reserved_future_output_bytes']
    private_reserve = sum(policy['new_private_caches'].values())
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(0 <= phase <= PUBLIC_CAP and project+reserve < policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-extra-reserve-private_reserve >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime < LIMITS['CPU_seconds'], 'RESOURCES')
    return {'phase_bytes': phase, 'project_with_reserves_bytes': project+reserve,
        'new_private_reserve_bytes': private_reserve, 'MemAvailable_bytes': memory}


def retain_failure(report, field, code, error):
    report[field] = {'code': code, 'type': type(error).__name__, 'message': str(error)[:256]}
    report['failure'] = report['failure'] or report[field]; report['passed'] = False


def bounded_result(report):
    if len(encoded(report)) <= RESULT_CAP: return report
    compact = {**report, 'passed': False, 'failure': {'code': 'RESULT_CAP'}, 'summary': None,
        'public_summary_omitted': True, 'complete_candidate_bytes': len(encoded(report)),
        'complete_candidate_sha256': contract_digest(report)}
    need(len(encoded(compact)) <= RESULT_CAP, 'BOUNDED_RESULT_CAP')
    return compact


def run(protocol, expected_sha):
    start = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    path = Path(protocol)
    need(path == ROOT/FINAL and not path.is_symlink() and re.fullmatch('[0-9a-f]{64}', expected_sha) is not None
        and digest(path) == expected_sha, 'FROZEN_PROTOCOL')
    plan = read(path); require_plan(plan); authenticate(plan); verify_approvals(plan)
    need(contract_digest(contracts()) == plan['metadata_contract_sha256'], 'METADATA_CONTRACT')
    need(not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'EXCLUSIVE_RESULT')
    report = {'schema': PHASE+'_result', 'passed': False, 'failure': None, 'metrics_completed': False,
        'protocol_sha256': expected_sha, 'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'metadata_contract_sha256': plan['metadata_contract_sha256'], 'id_result_sha256': FIXED[ID_RESULT],
        'id_summary_sha256': read(ROOT/ID_RESULT)['complete_summary_sha256'], 'summary': None,
        'complete_summary_sha256': None, 'ordered_metric_records_sha256': None, 'all_paired_records_sha256': None,
        'all_unmatched_records_sha256': None, 'candidate_pair_count': None, 'unmatched_rows': None,
        'source_files_sha256': SOURCE_FILES, 'all_input_pins_unchanged_after': False,
        'all_source_files_unchanged_before_after': False, 'original_parent_final_passed': False,
        'normalization_performed': False, 'physical_pairing_claimed': False, 'fitting_performed': False,
        'new_HTTP_model_LP_ODE_calls': 0, 'new_private_bytes': 0}
    old = id_utilities(); checked = False
    try:
        report['resources_before'] = resources(plan, prelaunch=True)
        old['source_snapshot'](); checked = True
        raw = (SOURCE_PRIVATE/'window_stats.xlsx').read_bytes()
        need(len(raw) == SOURCE_FILES['window_stats.xlsx']['bytes']
            and hashlib.sha256(raw).hexdigest() == SOURCE_FILES['window_stats.xlsx']['sha256'], 'RAM_SOURCE_BINDING')
        summary = metrics_from_workbook(raw, read(ROOT/ID_RESULT)['summary'])
        need(summary['rows'] == 22371 and summary['candidate_pair_count'] == 5944 and summary['unmatched_rows'] == 10483,
            'COMPLETE_FROZEN_POPULATIONS')
        report.update(passed=True, metrics_completed=True, summary=summary, complete_summary_sha256=contract_digest(summary),
            **{name: summary[name] for name in ('ordered_metric_records_sha256', 'all_paired_records_sha256',
                'all_unmatched_records_sha256', 'candidate_pair_count', 'unmatched_rows')})
    except Exception as error: retain_failure(report, 'failure', 'METRIC_AUDIT_FAILURE', error)
    try:
        old['source_snapshot'](); report['all_source_files_unchanged_before_after'] = checked
    except Exception as error: retain_failure(report, 'source_preservation_failure', 'SOURCE_PRESERVATION_FAILURE', error)
    try:
        need(digest(path) == expected_sha, 'PROTOCOL_CHANGED'); authenticate(plan); verify_approvals(plan)
        report['all_input_pins_unchanged_after'] = True; report['resources_after'] = resources(plan)
        need(time.monotonic()-start < LIMITS['whole_wall_seconds'], 'WALL_LIMIT')
    except Exception as error: retain_failure(report, 'final_check_failure', 'FINAL_CHECK_FAILURE', error)
    report['elapsed_wall_seconds'] = time.monotonic()-start; report = bounded_result(report)
    try: resources(plan, extra=len(encoded(report)))
    except Exception as error: retain_failure(report, 'final_check_failure', 'FINAL_CHECK_FAILURE', error)
    payload = encoded(bounded_result(report))
    descriptor = os.open(ROOT/RESULT, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        need(stream.write(payload) == len(payload), 'SHORT_RESULT_WRITE'); stream.flush(); os.fsync(stream.fileno())
    return report['passed']


class Manufactured(unittest.TestCase):
    @staticmethod
    def row(number, channel, cell, value, kind='n'):
        return {'row': number, 'values': ['Exp1', channel, 'Oligo', 'Glucose', '027', cell, value],
            'types': ['s', 's', 's', 's', 'n', 'n', kind], 'formula_mask': 0, 'cache_mask': 127}

    @staticmethod
    def expected_ids(records):
        selected = [{'row': row['row'], 'values': row['values'][:6], 'types': row['types'][:6],
            'formula_mask': row['formula_mask'] & 63, 'cache_mask': row['cache_mask'] & 63} for row in records]
        return id_utilities()['summarize_ids'](selected)

    @staticmethod
    def workbook():
        namespace = NS[1:-1]; relationship = REL[1:].split('}')[0]
        labels = ''.join('<c r="'+chr(65+i)+'1" t="inlineStr"><is><t>'+name+'</t></is></c>' for i, name in enumerate(HEADER))
        values = ['Exp1', 'PERCEVAL', 'Oligo', 'Glucose', '027', '001']
        cells = ''.join('<c r="'+chr(65+i)+'2" t="inlineStr"><is><t>'+value+'</t></is></c>' for i, value in enumerate(values))
        cells += '<c r="G2"><v>-1.25e+1</v></c>'
        parts = {'[Content_Types].xml': '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
            'xl/workbook.xml': '<workbook xmlns="'+namespace+'" xmlns:r="'+relationship+'"><sheets><sheet name="RawData" sheetId="2" r:id="raw"/></sheets></workbook>',
            'xl/_rels/workbook.xml.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="raw" Target="worksheets/sheet2.xml"/></Relationships>',
            'xl/worksheets/sheet2.xml': '<worksheet xmlns="'+namespace+'"><dimension ref="A1:G2"/><sheetData><row r="1">'+labels+'</row><row r="2">'+cells+'</row></sheetData></worksheet>'}
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            for name, text in parts.items(): archive.writestr(name, text)
        return stream.getvalue()

    def test_signed_literal_grammar_and_seven_field_projection(self):
        self.assertEqual(parse_metric('-1.25e+2', 'n', False), (Fraction(-125), []))
        self.assertEqual(parse_metric('+.5', 'str', False), (Fraction(1, 2), []))
        self.assertEqual(parse_metric('-0', 's', False), (Fraction(0), []))
        for numeric in (True, False, 1, 1.0):
            with self.assertRaises(ValueError): parse_metric(numeric, 'n', False)
        for token in (' 1', '1 ', 'NaN', 'Inf', '0x1', '1,2', '\u22121', '1e101', '1e-101', '1'*129):
            value, issues = parse_metric(token, 'n', False)
            self.assertIsNone(value); self.assertTrue(issues)
        self.assertEqual(parse_metric('3', 'n', True), (None, ['formula']))
        row = list(project_metrics(self.workbook(), expected_rows=1))[0]
        self.assertEqual(row['values'], ['Exp1', 'PERCEVAL', 'Oligo', 'Glucose', '027', '001', '-1.25e+1'])
        self.assertEqual(row['types'][-1], 'n'); self.assertEqual(row['cache_mask'], 64)
        payload = self.workbook(); old = id_utilities()
        ids = old['summarize_ids'](old['project_ids'](payload, expected_rows=1))
        stream = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(payload)) as original, zipfile.ZipFile(stream, 'w') as changed:
            for name in original.namelist():
                raw = original.read(name)
                if name == 'xl/worksheets/sheet2.xml':
                    raw = raw.replace(b'<c r="G2"><v>-1.25e+1</v></c>', b'<c r="G2" t="s"><v>CLOSED_METRIC_POISON</v></c>')
                changed.writestr(name, raw)
        with self.assertRaisesRegex(ValueError, 'FROZEN_ID_SUMMARY'):
            metrics_from_workbook(stream.getvalue(), {**ids, 'rows': 2}, expected_rows=1)
        with self.assertRaisesRegex(ValueError, 'SHARED_STRING_INDEX'):
            metrics_from_workbook(stream.getvalue(), ids, expected_rows=1)
        plan = {**profile_contract(), 'status': 'DRAFT', 'phase_files': list(PHASE_FILES),
            'input_sha256': dict.fromkeys(INPUTS, '0'*64), 'metadata_contract_sha256': '0'*64}
        require_plan(plan, frozen=False)

    def test_complete_frozen_pairs_signed_population_moments_and_unmatched(self):
        rows = [self.row(2, 'PERCEVAL', '1', '-1'), self.row(3, 'RAMPKAR2', '1', '2'),
            self.row(4, 'PERCEVAL', '2', '3'), self.row(5, 'RAMPKAR2', '2', '6'), self.row(6, 'RAMPKAR2', '3', '-5')]
        report = audit_metrics(rows, self.expected_ids(rows))
        pair = report['pairs'][0]
        self.assertEqual((report['rows'], report['candidate_pair_count']), (5, 2))
        self.assertEqual([pair[name] for name in ('mean_PERCEVAL', 'mean_RAMPKAR2', 'population_variance_PERCEVAL',
            'population_variance_RAMPKAR2', 'population_covariance')], ['1', '4', '4', '4', '4'])
        self.assertEqual(report['quality']['negative_rows'], 2)
        self.assertIsNone(report['quality']['mean'])
        self.assertEqual(report['quality']['mean_undefined_reason'], 'across_channel_mean_not_defined')
        unmatched = next(item for item in report['strata'] if item['population'] == 'unmatched')
        self.assertEqual((unmatched['statistics']['rows'], unmatched['statistics']['mean']), (1, '-5'))
        self.assertEqual(report['ordered_metric_records_sha256'], hashlib.sha256(b''.join(encoded(row) for row in rows)).hexdigest())
        self.assertFalse(report['normalization_performed']); self.assertFalse(report['physical_pairing_claimed'])
        large = {**report, 'manufactured_padding': 'x'*(RESULT_CAP+1000)}
        candidate = {'passed': True, 'failure': None, 'metrics_completed': True, 'summary': large,
            'complete_summary_sha256': hashlib.sha256(encoded(large)).hexdigest(),
            'ordered_metric_records_sha256': report['ordered_metric_records_sha256'],
            'all_paired_records_sha256': report['all_paired_records_sha256'],
            'all_unmatched_records_sha256': report['all_unmatched_records_sha256']}
        compact = bounded_result(candidate)
        self.assertFalse(compact['passed']); self.assertIsNone(compact['summary'])
        self.assertEqual(compact['failure']['code'], 'RESULT_CAP')
        self.assertEqual(compact['all_paired_records_sha256'], candidate['all_paired_records_sha256'])
        late = {'passed': True, 'failure': None}
        retain_failure(late, 'final_check_failure', 'FINAL_CHECK_FAILURE', ValueError('late resource guard'))
        self.assertEqual(late['failure']['code'], 'FINAL_CHECK_FAILURE'); self.assertFalse(late['passed'])

    def test_incomplete_strata_are_null_and_identity_change_stops_before_metrics(self):
        rows = [self.row(2, 'PERCEVAL', '1', None), self.row(3, 'RAMPKAR2', '1', '2'),
            self.row(4, 'PERCEVAL', '2', '3'), self.row(5, 'RAMPKAR2', '2', '6'), self.row(6, 'RAMPKAR2', '3', 'bad', 'e')]
        rows[3]['formula_mask'] = 64
        expected = self.expected_ids(rows)
        report = audit_metrics(rows, expected)
        self.assertEqual(report['pairs'][0]['deficient_pairs'], 2)
        self.assertTrue(all(report['pairs'][0][name] is None for name in ('mean_PERCEVAL', 'mean_RAMPKAR2',
            'population_variance_PERCEVAL', 'population_variance_RAMPKAR2', 'population_covariance')))
        self.assertEqual(report['quality']['issue_counts'], {'missing': 1, 'formula': 1, 'unsupported_type': 1, 'decimal_grammar': 1})
        self.assertTrue(all(item['statistics']['mean'] is None for item in report['strata']))
        rows[0]['values'][5] = 'changed'
        with self.assertRaisesRegex(ValueError, 'FROZEN_ID_SUMMARY'):
            audit_metrics(rows, expected)


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']: unittest.main(argv=[sys.argv[0]], verbosity=2)
    else:
        need(len(sys.argv) == 3, 'Use PROTOCOL_PATH SHA256 or --self-test')
        raise SystemExit(0 if run(Path(sys.argv[1]).absolute(), sys.argv[2]) else 1)
