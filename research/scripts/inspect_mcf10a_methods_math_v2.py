"""Publish the complete authenticated V1 OMML array with a larger envelope."""
import ast
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import sys
import tarfile
import time
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/inspect_mcf10a_methods_math_v2.py'
DOCUMENT = 'docs/MCF10A_METHODS_MATH_V2_PLAN.md'
PHASE = 'mcf10a_methods_math_v2'
POLICY = 'results/resource_budget_phase_v109.json'
PLAN = 'models/mcf10a_methods_math_v2.json'
PEER = 'results/mcf10a_methods_math_prelaunch_review_v2.json'
RESULT = 'results/mcf10a_methods_math_v2.json'
FINDINGS = 'docs/MCF10A_METHODS_MATH_V2_FINDINGS.md'
REVIEW = 'results/mcf10a_methods_math_review_v2.json'
CLOSURE = 'results/mcf10a_methods_math_preservation_v2.json'
HELPER = 'scripts/inspect_mcf10a_methods_math_v1.py'
OLD_PLAN = 'models/mcf10a_methods_math_v1.json'
OLD_RESULT = 'results/mcf10a_methods_math_v1.json'
OLD_REVIEW = 'results/mcf10a_methods_math_review_v1.json'
OLD_CLOSURE = 'results/mcf10a_methods_math_preservation_v1.json'
FIXED = {
    POLICY: '81e928aa59657f4bc2b78edd6548d2d778a5822d253d513188d370aa33f02a70',
    HELPER: '62c58127b5678699f9241356309c96264d3f3d513db37df1082ceff598b8fea6',
    OLD_PLAN: '927d54b4750d4365ba5aa03813bfe3e793ea4162811efa3b57580cbf1853ca35',
    OLD_RESULT: '5a470205cd06a7b189e8de66c6f0174de84827a6f0318e0a5a47ffd38b4fd6e1',
    OLD_REVIEW: '93c7c5ea2b83384a83d5b5daae417b8244b97a37e27d20085a9e9d825f114ef8',
    OLD_CLOSURE: '138cee060a8dabbd354d7f2e45a9f906d1c9dcd30a674952f336b21c629414d3'}
INPUTS = (*FIXED, SELF, DOCUMENT)
FILES = (SELF, DOCUMENT, PLAN, PEER, RESULT, FINDINGS, REVIEW, CLOSURE)
OUTPUT_CAPS = {RESULT: 73728, FINDINGS: 6144, REVIEW: 2048, CLOSURE: 8192}
COUNTS = {'blocked_math_roots': 0, 'direct_body_paragraphs': 25, 'exported_math_roots': 37,
    'permitted_math_elements': {'oMath': 37, 'oMathPara': 0}, 'table_subtrees_skipped': 13}
IDENTITY = {'counts': COUNTS, 'math_payload_bytes': 55757,
    'math_payload_sha256': 'c11f0fd8c5372b2c569a76b89ef656a9a0bb52056745f4f28e18b85103291a70'}
MAX_MATH = 65536


def need(condition, message):
    if not condition: raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode('utf-8')


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def verify_map(mapping):
    for name, expected in mapping.items():
        path = ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts
            and not path.is_symlink() and path.resolve() == path and path.is_file()
            and sha(path.read_bytes()) == expected, 'Public input changed: '+name)


def load_helper():
    verify_map({HELPER: FIXED[HELPER]})
    return runpy.run_path(str(ROOT/HELPER), run_name='immutable_methods_math_v1_helpers')


def collect_math(payload, helper, expected):
    """No V1 cap/global mutation: use explicit count and selected-root passes."""
    counts, selected, _ = helper['scan_math'](payload)
    second_counts, second_selected, trees = helper['scan_math'](payload, set(selected))
    need(encoded(counts) == encoded(second_counts) and selected == second_selected
        and len(trees) == len(selected), 'Two-pass complete-root agreement')
    canonical = encoded(trees)
    observed = {'counts': counts, 'math_payload_bytes': len(canonical), 'math_payload_sha256': sha(canonical)}
    need(encoded(observed) == encoded(expected), 'Complete V1 canonical identity')
    need(len(canonical) <= MAX_MATH, 'Complete math payload cap')
    return {**observed, 'math': trees, 'complete_parent_array_equal': True,
        'ordinary_paragraph_text_collected': False, 'table_text_collected': False,
        'equations_interpreted': False, 'external_fetch_calls': 0}


def validate_parent(parent, reviewed, closure, expected):
    """A new publication never changes the failed V1 stage's verdict."""
    audit = parent['math_audit']
    need(parent['passed'] is False and parent['failure'] == {'type': 'MATH_PAYLOAD_CAP'}
        and parent['private_files_unchanged'] is True and audit['passed'] is False
        and audit['failure'] == parent['failure'] and audit['math'] is None, 'Original V1 failure preserved')
    descriptor = {key: audit[key] for key in expected}
    need(encoded(descriptor) == encoded(expected) and reviewed['passed'] is True
        and reviewed['source_stage_passed'] is False and reviewed['complete_array_hash_verified'] is True
        and reviewed['public_private_unchanged'] is True and closure['preservation_passed'] is True
        and closure['source_stage_passed'] is False and closure['source_failure'] == 'MATH_PAYLOAD_CAP'
        and closure['full_math_published'] is False and closure['private_files_preserved'] is True,
        'Original failed-stage integrity review')
    need(reviewed['math_payload_bytes'] == closure['complete_math_payload_bytes'] == expected['math_payload_bytes']
        and reviewed['math_payload_sha256'] == closure['complete_math_payload_sha256'] == expected['math_payload_sha256'],
        'Parent review complete identity')
    return closure['private_journal']


def authenticate(plan):
    need(set(plan['input_sha256']) == set(INPUTS)
        and all(plan['input_sha256'][name] == expected for name, expected in FIXED.items()), 'Eight V2 inputs')
    verify_map(plan['input_sha256'])
    old_plan, parent, reviewed, closure = (read(name) for name in (OLD_PLAN, OLD_RESULT, OLD_REVIEW, OLD_CLOSURE))
    need(old_plan['status'] == 'FROZEN' and old_plan['schema'] == 'mcf10a_methods_math_v1'
        and encoded(old_plan['input_sha256']) == encoded(parent['input_sha256'])
        and old_plan['input_sha256'][HELPER] == FIXED[HELPER], 'Immutable V1 public source map')
    verify_map(old_plan['input_sha256'])
    for name in (OLD_PLAN, OLD_RESULT, OLD_REVIEW, HELPER):
        need(closure['entries'][name]['sha256'] == FIXED[name], 'Selected old closure entry')
    old_peer = 'results/mcf10a_methods_math_prelaunch_review_v1.json'
    verify_map({old_peer: parent['peer_sha256']})
    need(read(old_peer)['passed'] is True and read(old_peer)['protocol_sha256'] == FIXED[OLD_PLAN]
        and parent['protocol_sha256'] == reviewed['protocol_sha256'] == FIXED[OLD_PLAN]
        and reviewed['result_sha256'] == FIXED[OLD_RESULT]
        and reviewed['producer_sha256'] == FIXED[HELPER]
        and encoded(parent['source_chain']) == encoded(old_plan['source_chain']), 'V1 protocol/peer/review linkage')
    return validate_parent(parent, reviewed, closure, IDENTITY), old_plan['source_chain']


def resources(prelaunch=False):
    policy = read(POLICY)
    present = {name: (ROOT/name).stat().st_size for name in FILES if (ROOT/name).is_file()}
    profile_bytes = sum(present.get(name, 0) for name in (PLAN, PEER))
    forecast = sum(present.values())+max(0, 8192-profile_bytes)
    forecast += sum(max(0, cap-present.get(name, 0)) for name, cap in OUTPUT_CAPS.items())
    need(sum(present.get(name, 0) for name in (SELF, DOCUMENT)) <= 32768
        and profile_bytes <= 8192 and forecast <= 131072
        and all(present.get(name, 0) <= cap for name, cap in OUTPUT_CAPS.items()), 'Whole V2 allowance')
    future = sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future += policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    memory = next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining'] <= policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-future >= policy['minimum_filesystem_free_bytes']
        and memory >= (7516192768 if prelaunch else 6442450944) and usage.ru_maxrss*1024 <= 268435456
        and usage.ru_utime+usage.ru_stime < 15, 'Resource envelope')


def execute(read_sources, helper, chain, expected, before_final=lambda: None):
    """Injected reader keeps fixtures separate from the actual immutable cache."""
    report = {'passed': False, 'failure': None, 'math_audit': None, 'private_files_unchanged': False}
    try:
        payload = helper['load_xml'](read_sources(), chain)
        report.update(math_audit=collect_math(payload, helper, expected), passed=True)
    except Exception as error:
        report['passed'] = False
        report['failure'] = {'type': type(error).__name__, 'detail': str(error)[:100]}
    try:
        before_final()  # Restore the anchored whole deadline before fallible reads.
        read_sources(); report['private_files_unchanged'] = True
    except Exception as error:
        report['passed'] = False
        report['final_check_failure'] = {'type': type(error).__name__, 'detail': str(error)[:100]}
        if report['failure'] is None: report['failure'] = report['final_check_failure']
    return report


def publication_bytes(report):
    candidate = encoded(report)
    if len(candidate) <= OUTPUT_CAPS[RESULT]: return candidate
    reduced = dict(report, passed=False, failure={'type': 'RESULT_CAP'},
        full_candidate_bytes=len(candidate), full_candidate_sha256=sha(candidate))
    if report['math_audit'] is not None:
        reduced['math_audit'] = dict(report['math_audit'], math=None, publication_omitted=True)
    publication = encoded(reduced)
    need(len(publication) <= OUTPUT_CAPS[RESULT], 'Bounded false publication')
    return publication


def main(plan_sha, peer_sha):
    started = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    def expired(*_): raise TimeoutError('METHODS_MATH_V2_WALL')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.001, started+25-time.monotonic()))
    need(sha((ROOT/PLAN).read_bytes()) == plan_sha and sha((ROOT/PEER).read_bytes()) == peer_sha, 'Frozen plan/peer')
    plan, peer = read(PLAN), read(PEER)
    need(plan['schema'] == PHASE and plan['status'] == 'FROZEN' and plan['phase_files'] == list(FILES)
        and plan['maximum_complete_bytes'] == 131072 and plan['math_payload_maximum_bytes'] == MAX_MATH
        and encoded(plan['parent_array']) == encoded(IDENTITY) and peer['passed'] is True
        and peer['protocol_sha256'] == plan_sha, 'Publication-only frozen gate')
    expected_journal, chain = authenticate(plan); resources(prelaunch=True); helper = load_helper()
    need(not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'Fresh V2 output')
    def whole_deadline(): signal.setitimer(signal.ITIMER_REAL, max(.001, started+30-time.monotonic()))
    report = execute(lambda: helper['source_bytes'](expected_journal), helper, chain, IDENTITY, before_final=whole_deadline)
    report.update(schema=PHASE+'_result', protocol_sha256=plan_sha, peer_sha256=peer_sha,
        input_sha256=plan['input_sha256'], source_chain=chain,
        original_V1_source_stage_passed=False, original_V1_failure='MATH_PAYLOAD_CAP',
        original_V1_result_sha256=FIXED[OLD_RESULT], publication_only=True,
        HTTP_calls=0, extracted_files=0, new_private_bytes=0, tables_or_fit_values_decoded=0,
        equations_interpreted=False, parameter_adoption=False)
    if time.monotonic()-started >= 25:
        report['passed'] = False
        if report['failure'] is None: report['failure'] = {'type': 'WORK_DEADLINE'}
    signal.setitimer(signal.ITIMER_REAL, max(.001, started+30-time.monotonic()))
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
    helper = load_helper()  # Source import only; none of its private readers run.
    def fixture(extra=0):
        W, M = helper['W'][:-1], helper['M'][:-1]
        roots = ['<m:oMath><m:r><m:t>'+('x'*(extra+1) if index == 0 else 'x')+'</m:t></m:r></m:oMath>' for index in range(37)]
        body = '<w:p>'+''.join(roots)+'</w:p>'+('<w:p/>'*24)+('<w:tbl/>'*13)
        payload = ('<w:document xmlns:w="'+W+'" xmlns:m="'+M+'"><w:body>'+body+'</w:body></w:document>').encode()
        counts, selected, _ = helper['scan_math'](payload)
        _, _, trees = helper['scan_math'](payload, set(selected))
        descriptor = {'counts': counts, 'math_payload_bytes': len(encoded(trees)), 'math_payload_sha256': sha(encoded(trees))}
        package = io.BytesIO()
        with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED) as archive: archive.writestr('word/document.xml', payload)
        docx = package.getvalue(); outer = io.BytesIO()
        with tarfile.open(fileobj=outer, mode='w') as archive:
            member = tarfile.TarInfo('fixture.docx'); member.size = len(docx); archive.addfile(member, io.BytesIO(docx))
        compressed = gzip.compress(outer.getvalue())
        chain = {'tgz_bytes': len(compressed), 'tgz_sha256': sha(compressed), 'member': 'fixture.docx',
            'docx_bytes': len(docx), 'docx_sha256': sha(docx), 'XML_bytes': len(payload), 'XML_sha256': sha(payload)}
        return payload, compressed, chain, descriptor
    class Tests(unittest.TestCase):
        def test_complete_array_and_original_failure_remain_distinct(self):
            payload, compressed, chain, expected = fixture(30000)
            self.assertGreater(expected['math_payload_bytes'], 16384)
            report = execute(lambda: compressed, helper, chain, expected)
            self.assertTrue(report['passed']); self.assertTrue(report['private_files_unchanged'])
            self.assertEqual(len(report['math_audit']['math']), 37)
            self.assertEqual(encoded(report['math_audit']['counts']), encoded(COUNTS))
            parent = {'passed': False, 'failure': {'type': 'MATH_PAYLOAD_CAP'}, 'private_files_unchanged': True,
                'math_audit': dict(expected, passed=False, failure={'type': 'MATH_PAYLOAD_CAP'}, math=None)}
            reviewed = {'passed': True, 'source_stage_passed': False, 'complete_array_hash_verified': True,
                'public_private_unchanged': True, 'math_payload_bytes': expected['math_payload_bytes'],
                'math_payload_sha256': expected['math_payload_sha256']}
            closure = {'preservation_passed': True, 'source_stage_passed': False, 'source_failure': 'MATH_PAYLOAD_CAP',
                'full_math_published': False, 'private_files_preserved': True, 'private_journal': {'fixture': True},
                'complete_math_payload_bytes': expected['math_payload_bytes'], 'complete_math_payload_sha256': expected['math_payload_sha256']}
            self.assertEqual(validate_parent(parent, reviewed, closure, expected), {'fixture': True})
            parent['passed'] = True
            with self.assertRaises(ValueError): validate_parent(parent, reviewed, closure, expected)
        def test_identity_mismatch_never_publishes_subset(self):
            payload, _, _, expected = fixture()
            for bad in (dict(expected, math_payload_sha256='0'*64), dict(expected, math_payload_bytes=1), dict(expected, counts={})):
                with self.assertRaises(ValueError): collect_math(payload, helper, bad)
        def test_final_read_runs_after_each_outcome_and_can_clear_success(self):
            _, compressed, chain, expected = fixture()
            events = []
            def reader():
                events.append('read')
                if len(events) > 1: raise ValueError('Final source changed')
                return compressed
            report = execute(reader, helper, chain, expected, before_final=lambda: events.append('whole_deadline'))
            self.assertEqual(events, ['read', 'whole_deadline', 'read'])
            self.assertFalse(report['passed']); self.assertIsNotNone(report['failure'])
            events.clear()
            def broken(): events.append('read'); raise ValueError('Original')
            report = execute(broken, helper, chain, expected, before_final=lambda: events.append('whole_deadline'))
            self.assertEqual(events, ['read', 'whole_deadline', 'read'])
            self.assertEqual(report['failure']['detail'], 'Original'); self.assertFalse(report['passed'])
            # Execute only this owned exception handler with an injected late alarm.
            parsed = ast.parse(Path(__file__).read_text())
            function = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == 'execute')
            handler = next(node for node in function.body if isinstance(node, ast.Try)).handlers[0]
            witness = {'report': {'passed': True, 'failure': None}, 'error': TimeoutError('Late alarm')}
            exec(compile(ast.Module(body=handler.body, type_ignores=[]), '<owned-handler-fixture>', 'exec'), witness)
            self.assertFalse(witness['report']['passed']); self.assertIsNotNone(witness['report']['failure'])
        def test_maximum_publication_and_false_overflow(self):
            _, _, _, small = fixture()
            payload, _, _, expected = fixture(MAX_MATH-small['math_payload_bytes'])
            self.assertEqual(expected['math_payload_bytes'], MAX_MATH)
            report = {'schema': PHASE+'_result', 'passed': True, 'failure': None,
                'math_audit': collect_math(payload, helper, expected), 'input_sha256': {name: 'f'*64 for name in INPUTS},
                'protocol_sha256': 'f'*64, 'peer_sha256': 'e'*64, 'original_V1_result_sha256': FIXED[OLD_RESULT],
                'original_V1_source_stage_passed': False, 'original_V1_failure': 'MATH_PAYLOAD_CAP'}
            self.assertEqual(publication_bytes(report), encoded(report))
            report['extra_diagnostic'] = 'x'*10000
            candidate = encoded(report); reduced = json.loads(publication_bytes(report))
            self.assertFalse(reduced['passed']); self.assertIsNone(reduced['math_audit']['math'])
            self.assertEqual(reduced['full_candidate_sha256'], sha(candidate))
            self.assertEqual(reduced['math_audit']['counts'], expected['counts'])
    outcome = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    need(outcome.wasSuccessful(), 'Manufactured fixtures failed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']: self_test()
    else:
        need(len(sys.argv) == 3, 'Use PLAN_SHA PEER_SHA or --self-test')
        raise SystemExit(0 if main(*sys.argv[1:]) else 1)
