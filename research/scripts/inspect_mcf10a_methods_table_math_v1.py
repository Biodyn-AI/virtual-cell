"""Structural table OMML only; ordinary cell text and field results stay closed."""
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import sys
import time
import unittest
import xml.parsers.expat

ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/inspect_mcf10a_methods_table_math_v1.py'
DOCUMENT = 'docs/MCF10A_METHODS_TABLE_MATH_V1_PLAN.md'
PHASE = 'mcf10a_methods_table_math_v1'
POLICY = 'results/resource_budget_phase_v112.json'
PLAN = 'models/mcf10a_methods_table_math_v1.json'
PEER = 'results/mcf10a_methods_table_math_prelaunch_review_v1.json'
RESULT = 'results/mcf10a_methods_table_math_v1.json'
FINDINGS = 'docs/MCF10A_METHODS_TABLE_MATH_V1_FINDINGS.md'
REVIEW = 'results/mcf10a_methods_table_math_review_v1.json'
CLOSURE = 'results/mcf10a_methods_table_math_preservation_v1.json'
HELPER = 'scripts/inspect_mcf10a_methods_math_v1.py'
OLD_PLAN = 'models/mcf10a_methods_math_v1.json'
OLD_RESULT = 'results/mcf10a_methods_math_v1.json'
OLD_REVIEW = 'results/mcf10a_methods_math_review_v1.json'
OLD_CLOSURE = 'results/mcf10a_methods_math_preservation_v1.json'
FIXED = {
    POLICY: '9b575a4301bcabd7dda455989134ad5830495de0a3f0b8fa97f62aaf6750f182',
    HELPER: '62c58127b5678699f9241356309c96264d3f3d513db37df1082ceff598b8fea6',
    OLD_PLAN: '927d54b4750d4365ba5aa03813bfe3e793ea4162811efa3b57580cbf1853ca35',
    OLD_RESULT: '5a470205cd06a7b189e8de66c6f0174de84827a6f0318e0a5a47ffd38b4fd6e1',
    OLD_REVIEW: '93c7c5ea2b83384a83d5b5daae417b8244b97a37e27d20085a9e9d825f114ef8',
    OLD_CLOSURE: '138cee060a8dabbd354d7f2e45a9f906d1c9dcd30a674952f336b21c629414d3'}
INPUTS = (*FIXED, SELF, DOCUMENT)
FILES = (SELF, DOCUMENT, PLAN, PEER, RESULT, FINDINGS, REVIEW, CLOSURE)
OUTPUT_CAPS = {RESULT: 540672, FINDINGS: 8192, REVIEW: 4096, CLOSURE: 8192}
MAX_XML = 262144
MAX_MATH = 524288
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math}'
MC = 'http://schemas.openxmlformats.org/markup-compatibility/2006}'
BLOCKED = {W+name for name in ('fldSimple', 'instrText', 'drawing', 'pict', 'object', 'altChunk', 'del', 'moveFrom')}
BLOCKED.add(MC+'AlternateContent')


def need(condition, message):
    if not condition: raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode('utf-8')


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def short_name(name):
    for namespace, prefix in ((W, 'w:'), (M, 'm:'), (MC, 'mc:'), ('http://www.w3.org/XML/1998/namespace}', 'xml:')):
        if name.startswith(namespace): return prefix+name[len(namespace):]
    return name


def scan_tables(payload, selected=None):
    """Count without text first; collect only complete preapproved roots second."""
    need(type(payload) is bytes and len(payload) <= MAX_XML, 'XML byte bound')
    parser = xml.parsers.expat.ParserCreate(namespace_separator='}')
    stack = []; table_stack = []; tables = []; paragraph = None; field_depth = 0
    candidate = None; ordinal = 0; nodes = []; trees = []; eligible = []
    position = {'row': 0, 'cell': 0, 'paragraph': 0}
    counts = {'body_paragraphs': 0, 'all_tables': 0, 'top_level_tables': 0,
        'nested_tables_excluded': 0, 'other_tables_excluded': 0,
        'candidate_math_roots': 0, 'eligible_math_roots': 0, 'blocked_math_roots': 0}
    top_table = [W+'document', W+'body', W+'tbl']
    cell_paragraph = top_table+[W+'tr', W+'tc', W+'p']
    def reject(*_): raise ValueError('DTD and entities forbidden')
    parser.StartDoctypeDeclHandler = reject; parser.EntityDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    def start(tag, attributes):
        nonlocal paragraph, field_depth, candidate, ordinal
        stack.append(tag); need(len(stack) <= 32, 'XML depth bound')
        if len(stack) == 1: need(tag == W+'document', 'Word document root')
        if stack == [W+'document', W+'body', W+'p']: counts['body_paragraphs'] += 1
        if tag == W+'tbl':
            nested = bool(table_stack); direct = stack == top_table
            counts['all_tables'] += 1
            counts['top_level_tables' if direct else 'nested_tables_excluded' if nested else 'other_tables_excluded'] += 1
            table = {'ordinal': len(tables)+1, 'parent_table': table_stack[-1]['ordinal'] if nested else None,
                'body_paragraphs_before': counts['body_paragraphs'], 'source_line': parser.CurrentLineNumber,
                'scope': 'top_level_cell_paragraphs' if direct else 'nested_table_excluded' if nested else 'not_direct_body_table_excluded',
                'rows': 0, 'cells': 0, 'cell_paragraphs': 0, 'candidate_math_roots': 0,
                'eligible_math_roots': 0, 'blocked_math_roots': 0}
            tables.append(table); table_stack.append(table)
            if direct: position.update(row=0, cell=0, paragraph=0)
        if stack == top_table+[W+'tr']:
            table_stack[-1]['rows'] += 1
            position.update(row=position['row']+1, cell=0, paragraph=0)
        if stack == top_table+[W+'tr', W+'tc']:
            table_stack[-1]['cells'] += 1
            position.update(cell=position['cell']+1, paragraph=0)
        if stack == cell_paragraph:
            table_stack[-1]['cell_paragraphs'] += 1
            position['paragraph'] += 1
            paragraph = {'table': table_stack[-1]['ordinal'], **position}
            field_depth = 0
        blocked = any(name in BLOCKED for name in stack) or len(table_stack) > 1 or W+'p' in stack[6:]
        if candidate is not None and (blocked or tag == W+'fldChar'): candidate['blocked'] = True
        if paragraph is not None and not blocked and tag == W+'fldChar':
            kind = attributes.get(W+'fldCharType')
            if kind == 'begin': field_depth += 1
            elif kind == 'end': need(field_depth > 0, 'Unbalanced field'); field_depth -= 1
            elif kind == 'separate': need(field_depth > 0, 'Unbalanced field')
            else: raise ValueError('Unknown field marker')
        if candidate is None and tag in (M+'oMath', M+'oMathPara') and table_stack:
            ordinal += 1; table = table_stack[-1]
            permitted = paragraph is not None and not blocked and field_depth == 0
            candidate = {'ordinal': ordinal, 'table': table['ordinal'], 'depth': len(stack),
                'blocked': not permitted, 'location': dict(paragraph) if permitted else None,
                'source_line': parser.CurrentLineNumber}
            counts['candidate_math_roots'] += 1; table['candidate_math_roots'] += 1
        if candidate is not None and selected is not None and candidate['ordinal'] in selected:
            node = {'tag': short_name(tag), 'attributes': [[short_name(key), value] for key, value in sorted(attributes.items())], 'content': []}
            if nodes: nodes[-1]['content'].append(node)
            nodes.append(node)
    def end(tag):
        nonlocal candidate, paragraph
        if candidate is not None and selected is not None and candidate['ordinal'] in selected:
            node = nodes.pop()
            if not nodes: trees.append({'ordinal': candidate['ordinal'], **candidate['location'],
                'source_line': candidate['source_line'], 'tree': node})
        if candidate is not None and len(stack) == candidate['depth']:
            table = tables[candidate['table']-1]
            key = 'blocked_math_roots' if candidate['blocked'] else 'eligible_math_roots'
            counts[key] += 1; table[key] += 1
            if not candidate['blocked']: eligible.append(candidate['ordinal'])
            candidate = None
        if stack == cell_paragraph:
            need(field_depth == 0, 'Unclosed field'); paragraph = None
        if tag == W+'tbl': table_stack.pop()
        need(stack and stack[-1] == tag, 'XML balance'); stack.pop()
    def characters(value):
        if nodes:
            content = nodes[-1]['content']
            if content and type(content[-1]) is str: content[-1] += value
            else: content.append(value)
    parser.StartElementHandler = start; parser.EndElementHandler = end
    if selected is not None: parser.CharacterDataHandler = characters
    try: parser.Parse(payload, True)
    except xml.parsers.expat.ExpatError as error: raise ValueError('XML format') from error
    need(not stack and not table_stack, 'Complete XML traversal')
    return counts, tables, eligible, trees


def inspect_table_math(payload):
    counts, tables, eligible, _ = scan_tables(payload)
    again, table_copy, selected, trees = scan_tables(payload, set(eligible))
    need(encoded(counts) == encoded(again) and encoded(tables) == encoded(table_copy)
        and eligible == selected and [row['ordinal'] for row in trees] == eligible, 'Exact two-pass eligible coverage')
    publication = encoded(trees); complete = len(publication) <= MAX_MATH
    return {'passed': complete, 'failure': None if complete else {'type': 'MATH_PAYLOAD_CAP'},
        'counts': counts, 'tables': tables, 'eligible_ordinals_sha256': sha(encoded(eligible)),
        'math': trees if complete else None, 'math_payload_bytes': len(publication),
        'math_payload_sha256': sha(publication), 'ordinary_table_text_collected': False,
        'inline_math_collected': False, 'field_results_collected': False, 'equations_interpreted': False}


def verify_map(mapping):
    for name, expected in mapping.items():
        path = ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and not path.is_symlink()
            and path.resolve() == path and path.is_file() and sha(path.read_bytes()) == expected, 'Public pin changed: '+name)


def authenticate(plan):
    need(set(plan['input_sha256']) == set(INPUTS)
        and all(plan['input_sha256'][name] == expected for name, expected in FIXED.items()), 'Eight selected public inputs')
    verify_map(plan['input_sha256'])
    old_plan, parent, reviewed, closure = (read(name) for name in (OLD_PLAN, OLD_RESULT, OLD_REVIEW, OLD_CLOSURE))
    need(old_plan['status'] == 'FROZEN' and old_plan['schema'] == 'mcf10a_methods_math_v1'
        and encoded(old_plan['input_sha256']) == encoded(parent['input_sha256'])
        and old_plan['input_sha256'][HELPER] == FIXED[HELPER], 'Original selected source map')
    verify_map(old_plan['input_sha256'])
    for name in (OLD_PLAN, OLD_RESULT, OLD_REVIEW, HELPER):
        need(closure['entries'][name]['sha256'] == FIXED[name], 'Original selected closure link')
    old_peer = 'results/mcf10a_methods_math_prelaunch_review_v1.json'
    verify_map({old_peer: parent['peer_sha256']})
    need(read(old_peer)['passed'] is True and read(old_peer)['protocol_sha256'] == FIXED[OLD_PLAN]
        and parent['protocol_sha256'] == reviewed['protocol_sha256'] == FIXED[OLD_PLAN]
        and reviewed['result_sha256'] == FIXED[OLD_RESULT] and reviewed['producer_sha256'] == FIXED[HELPER]
        and parent['passed'] is False and parent['failure'] == {'type': 'MATH_PAYLOAD_CAP'}
        and parent['private_files_unchanged'] is True and reviewed['passed'] is True
        and reviewed['source_stage_passed'] is False and reviewed['public_private_unchanged'] is True
        and closure['preservation_passed'] is True and closure['private_files_preserved'] is True
        and closure['source_stage_passed'] is False, 'Immutable failed inline-only parent')
    need(encoded(parent['source_chain']) == encoded(old_plan['source_chain'])
        and parent['math_audit']['counts']['direct_body_paragraphs'] == 25
        and parent['math_audit']['counts']['table_subtrees_skipped'] == 13, 'Original source and placement counts')
    return closure['private_journal'], old_plan['source_chain']


def load_helper():
    verify_map({HELPER: FIXED[HELPER]})
    return runpy.run_path(str(ROOT/HELPER), run_name='immutable_methods_container_helpers')


def resources(prelaunch=False):
    policy = read(POLICY)
    present = {name: (ROOT/name).stat().st_size for name in FILES if (ROOT/name).is_file()}
    profiles = sum(present.get(name, 0) for name in (PLAN, PEER))
    forecast = sum(present.values())+max(0, 8192-profiles)
    forecast += sum(max(0, cap-present.get(name, 0)) for name, cap in OUTPUT_CAPS.items())
    need(sum(present.get(name, 0) for name in (SELF, DOCUMENT)) <= 32768 and profiles <= 8192
        and forecast <= 602112 and all(present.get(name, 0) <= cap for name, cap in OUTPUT_CAPS.items()), 'Whole table-math cap')
    future = sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future += policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    memory = next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining'] <= policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-future >= policy['minimum_filesystem_free_bytes']
        and memory >= (7516192768 if prelaunch else 6442450944) and usage.ru_maxrss*1024 <= 268435456
        and usage.ru_utime+usage.ru_stime < 15, 'Resource envelope')


def execute(read_sources, helper, chain, before_final=lambda: None):
    report = {'passed': False, 'failure': None, 'math_audit': None, 'private_files_unchanged': False}
    try:
        payload = helper['load_xml'](read_sources(), chain)
        audit = inspect_table_math(payload)
        report.update(math_audit=audit, passed=audit['passed'], failure=audit['failure'])
    except Exception as error:
        report['passed'] = False
        report['failure'] = {'type': type(error).__name__, 'detail': str(error)[:100]}
    try:
        before_final(); read_sources(); report['private_files_unchanged'] = True
    except Exception as error:
        report['passed'] = False
        report['final_check_failure'] = {'type': type(error).__name__, 'detail': str(error)[:100]}
        if report['failure'] is None: report['failure'] = report['final_check_failure']
    return report


def publication_bytes(report):
    candidate = encoded(report)
    if len(candidate) <= OUTPUT_CAPS[RESULT]: return candidate
    reduced = dict(report, passed=False, failure={'type': 'RESULT_CAP'},
        pre_publication_failure=report['failure'],
        full_candidate_bytes=len(candidate), full_candidate_sha256=sha(candidate))
    if report['math_audit'] is not None:
        reduced['math_audit'] = dict(report['math_audit'], math=None, publication_omitted=True)
    publication = encoded(reduced); need(len(publication) <= OUTPUT_CAPS[RESULT], 'Bounded false publication')
    return publication


def main(plan_sha, peer_sha):
    started = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    def expired(*_): raise TimeoutError('METHODS_TABLE_MATH_WALL')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.001, started+25-time.monotonic()))
    need(sha((ROOT/PLAN).read_bytes()) == plan_sha and sha((ROOT/PEER).read_bytes()) == peer_sha, 'Frozen plan/peer')
    plan, peer = read(PLAN), read(PEER)
    need(plan['schema'] == PHASE and plan['status'] == 'FROZEN' and plan['phase_files'] == list(FILES)
        and plan['maximum_complete_bytes'] == 602112 and plan['math_payload_maximum_bytes'] == MAX_MATH
        and plan['expected_tables'] == 13 and peer['passed'] is True and peer['protocol_sha256'] == plan_sha, 'Table-only frozen gate')
    journal, chain = authenticate(plan); resources(prelaunch=True); helper = load_helper()
    need(not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'Fresh table-math output')
    def whole_deadline(): signal.setitimer(signal.ITIMER_REAL, max(.001, started+30-time.monotonic()))
    report = execute(lambda: helper['source_bytes'](journal), helper, chain, before_final=whole_deadline)
    report.update(schema=PHASE+'_result', protocol_sha256=plan_sha, peer_sha256=peer_sha,
        input_sha256=plan['input_sha256'], source_chain=chain, original_inline_V1_source_stage_passed=False,
        original_inline_V1_failure='MATH_PAYLOAD_CAP',
        HTTP_calls=0, extracted_files=0, new_private_bytes=0, ordinary_table_text_collected=False,
        equations_interpreted=False, parameter_adoption=False)
    audit = report['math_audit']
    if audit is not None and (audit['counts']['all_tables'] != 13 or audit['counts']['body_paragraphs'] != 25):
        report['passed'] = False
        if report['failure'] is None: report['failure'] = {'type': 'ORIGINAL_PLACEMENT_COVERAGE'}
    if time.monotonic()-started >= 25:
        report['passed'] = False
        if report['failure'] is None: report['failure'] = {'type': 'WORK_DEADLINE'}
    whole_deadline()
    try:
        authenticate(plan); resources(); need(time.monotonic()-started < 30, 'Whole wall')
    except Exception as error:
        report['passed'] = False
        report['final_check_failure'] = {'type': type(error).__name__, 'detail': str(error)[:100]}
        if report['failure'] is None: report['failure'] = report['final_check_failure']
    report['elapsed_seconds'] = time.monotonic()-started
    publication = publication_bytes(report)
    descriptor = os.open(ROOT/RESULT, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        need(stream.write(publication) == len(publication), 'Complete publication'); stream.flush(); os.fsync(stream.fileno())
    passed = json.loads(publication)['passed']
    print(json.dumps({'passed': passed, 'result_sha256': sha(publication)}))
    return passed


def self_test():
    def document(body):
        return ('<w:document xmlns:w="'+W[:-1]+'" xmlns:m="'+M[:-1]+'" xmlns:mc="'+MC[:-1]+'"><w:body>'+body+'</w:body></w:document>').encode()
    def math(text='x'):
        return '<m:oMath><m:r><m:t>'+text+'</m:t></m:r></m:oMath>'
    def table(content):
        return '<w:tbl><w:tr><w:tc><w:p>'+content+'</w:p></w:tc></w:tr></w:tbl>'
    class Tests(unittest.TestCase):
        def test_placements_whole_structures_and_no_ordinary_text(self):
            fraction = '<m:oMath><m:f><m:num><m:r><m:t>a</m:t></m:r></m:num><m:den><m:sSubSup><m:e/><m:sub/><m:sup/></m:sSubSup></m:den></m:f></m:oMath>'
            raw = document('<w:p>'+math('INLINE_SECRET')+'</w:p>'+table('<w:r><w:t>VALUE_SECRET</w:t></w:r>'+fraction)+'<w:p/>'+table(math('allowed')))
            audit = inspect_table_math(raw)
            self.assertTrue(audit['passed']); self.assertEqual(audit['counts']['all_tables'], 2)
            self.assertEqual(audit['counts']['eligible_math_roots'], 2)
            self.assertEqual([row['body_paragraphs_before'] for row in audit['tables']], [1, 2])
            root = audit['math'][0]
            self.assertEqual((root['table'], root['row'], root['cell'], root['paragraph']), (1, 1, 1, 1))
            node = root['tree']['content'][0]
            self.assertEqual([child['tag'] for child in node['content']], ['m:num', 'm:den'])
            self.assertEqual([child['tag'] for child in node['content'][1]['content'][0]['content']], ['m:e', 'm:sub', 'm:sup'])
            self.assertNotIn(b'SECRET', encoded(audit))
            multiple = '<w:tbl><w:tr><w:tc><w:p>'+math()+'</w:p><w:p>'+math()+'</w:p></w:tc><w:tc><w:p>'+math()+'</w:p></w:tc></w:tr><w:tr><w:tc><w:p>'+math()+'</w:p></w:tc></w:tr></w:tbl>'
            positions = inspect_table_math(document(multiple))['math']
            self.assertEqual([(row['row'], row['cell'], row['paragraph']) for row in positions], [(1, 1, 1), (1, 1, 2), (1, 2, 1), (2, 1, 1)])
        def test_nested_tables_paragraphs_fields_and_blocked_roots(self):
            content = '<w:sdt><w:p>'+math('NESTED_P_SECRET')+'</w:p></w:sdt>'
            for tag in ('w:fldSimple', 'w:drawing', 'w:pict', 'w:object', 'w:altChunk', 'w:del', 'w:moveFrom', 'mc:AlternateContent'):
                content += '<'+tag+'>'+math('BLOCKED_SECRET')+'</'+tag+'>'
            content += '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'+math('FIELD_SECRET')
            content += '<w:r><w:fldChar w:fldCharType="end"/></w:r>'+math('allowed')
            content += table(math('NESTED_TABLE_SECRET'))
            raw = document(table(content))
            audit = inspect_table_math(raw)
            self.assertEqual(audit['counts']['all_tables'], 2)
            self.assertEqual(audit['counts']['nested_tables_excluded'], 1)
            self.assertEqual(len(audit['math']), 1); self.assertNotIn(b'SECRET', encoded(audit))
            for poison in ('<w:p/>', '<w:object/>', '<mc:AlternateContent/>', '<w:tbl/>'):
                audit = inspect_table_math(document(table('<m:oMath><m:r><m:t>SECRET</m:t></m:r>'+poison+'</m:oMath>')))
                self.assertEqual(audit['math'], []); self.assertEqual(audit['counts']['blocked_math_roots'], 1)
        def test_entities_depth_field_balance_zero_and_full_cap(self):
            with self.assertRaises(ValueError): inspect_table_math(b'<!DOCTYPE x [<!ENTITY y SYSTEM "file:///closed">]><x/>')
            with self.assertRaises(ValueError): inspect_table_math(document(table('<m:r>'*32+'</m:r>'*32)))
            for kind in ('end', 'separate', 'unknown'):
                with self.assertRaises(ValueError): inspect_table_math(document(table('<w:fldChar w:fldCharType="'+kind+'"/>')))
            with self.assertRaises(ValueError): inspect_table_math(document(table('<w:fldChar w:fldCharType="begin"/>')))
            empty = inspect_table_math(document(table('<w:r><w:t>CLOSED</w:t></w:r>')))
            self.assertTrue(empty['passed']); self.assertEqual(empty['math'], [])
            # Multibyte JSON escaping can exceed the output cap while XML stays bounded.
            capped = inspect_table_math(document(table(math('\u00a0'*90000))))
            self.assertFalse(capped['passed']); self.assertIsNone(capped['math'])
            self.assertEqual(capped['counts']['eligible_math_roots'], 1)
            self.assertGreater(capped['math_payload_bytes'], MAX_MATH)
            base = inspect_table_math(document('<w:p/>'*25+table(math())+table('')*12))
            remaining = MAX_MATH-base['math_payload_bytes']
            text = 'x'+'\u00a0'*(remaining//6)+'x'*(remaining%6)
            full = inspect_table_math(document('<w:p/>'*25+table(math(text))+table('')*12))
            self.assertTrue(full['passed']); self.assertEqual(full['math_payload_bytes'], MAX_MATH)
            proof = {'schema': PHASE+'_result', 'passed': True, 'failure': None, 'math_audit': full,
                'input_sha256': {name: 'f'*64 for name in INPUTS}, 'extra_provenance': 'p'*2048}
            self.assertEqual(publication_bytes(proof), encoded(proof))
        def test_preservation_checks_and_publication_false_never_promote(self):
            events = []
            def reader(): events.append('read'); return b'fixture'
            fake = {'load_xml': lambda *_: document(table(math()))}
            report = execute(reader, fake, {}, before_final=lambda: events.append('whole'))
            self.assertTrue(report['passed']); self.assertEqual(events, ['read', 'whole', 'read'])
            def broken(): raise ValueError('source changed')
            report = execute(broken, fake, {}, before_final=lambda: None)
            self.assertFalse(report['passed']); self.assertFalse(report['private_files_unchanged'])
            # Publication keeps all counts and full-candidate identity on false overflow.
            report = dict(report, math_audit=inspect_table_math(document(table(math('x'*5000)))), extra='x'*535000)
            candidate = encoded(report); published = json.loads(publication_bytes(report))
            self.assertFalse(published['passed']); self.assertIsNone(published['math_audit']['math'])
            self.assertEqual(published['full_candidate_sha256'], sha(candidate))
            self.assertEqual(published['pre_publication_failure'], report['failure'])
    outcome = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    need(outcome.wasSuccessful(), 'Manufactured fixtures failed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']: self_test()
    else:
        need(len(sys.argv) == 3, 'Use PLAN_SHA PEER_SHA or --self-test')
        raise SystemExit(0 if main(*sys.argv[1:]) else 1)
