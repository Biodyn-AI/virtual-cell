"""Count and retain direct-body OMML trees without interpreting equations."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import stat
import sys
import tarfile
import time
import xml.parsers.expat
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/inspect_mcf10a_methods_math_v1.py'
TEST = 'tests/test_mcf10a_methods_math_v1.py'
DOCUMENT = 'docs/MCF10A_METHODS_MATH_V1_PLAN.md'
PHASE = 'mcf10a_methods_math_v1'
PLAN = 'models/mcf10a_methods_math_v1.json'
PEER = 'results/mcf10a_methods_math_prelaunch_review_v1.json'
RESULT = 'results/mcf10a_methods_math_v1.json'
FINDINGS = 'docs/MCF10A_METHODS_MATH_V1_FINDINGS.md'
REVIEW = 'results/mcf10a_methods_math_review_v1.json'
CLOSURE = 'results/mcf10a_methods_math_preservation_v1.json'
FILES = (SELF, TEST, DOCUMENT, PLAN, PEER, RESULT, FINDINGS, REVIEW, CLOSURE)
OUTPUT_CAPS = {RESULT: 20480, FINDINGS: 3072, REVIEW: 1024, CLOSURE: 3072}
POLICY = 'results/resource_budget_phase_v108.json'
A_RESULT = 'results/mcf10a_processed_source_access_v1.json'
B1_RESULT = 'results/mcf10a_processed_source_structure_v1.json'
B2_PLAN = 'models/mcf10a_processed_source_annotations_v1.json'
B2_RESULT = 'results/mcf10a_processed_source_annotations_v1.json'
B2_REVIEW = 'results/mcf10a_processed_source_annotations_saved_review_v1.json'
B2_CLOSURE = 'results/mcf10a_processed_source_annotations_preservation_v1.json'
FIXED = {
    POLICY: '9f08c87bff0f450e91e4bb2fb3f3363900a467ecf0b481e634b50c895cc51e6d',
    A_RESULT: '3f6864bd96b2c23e4822bdb51ed8a49eb4d2b71f5162736fbe4c074f27d0ffac',
    B1_RESULT: '33c3c68ac110fccb78b6bdcddd0a5270b68ef77965a70220d57b592d8acc8f4b',
    B2_PLAN: 'a8f64d2d10bfbd95eb066cb49a8518471b43825cddb8bd3c5d744fb511abeb77',
    B2_RESULT: 'c365ea0717c3eedaa73ee0435c5b57da3c3e9226ad113b85a96202d57fa87b82',
    B2_REVIEW: 'd5c3941c9156b7aff8a44c6a981a98cfb4704fd420e4d81b78bc923f60cc476c',
    B2_CLOSURE: '3d4643c5a1d918c12c5c572004d8c891589ed1d784f5244ec7eaa3aea258bd6e'}
INPUTS = (*FIXED, SELF, TEST, DOCUMENT)
CACHE = Path('/home/ubuntu/.cache/vhcell-mcf10a-processed-sources-v1')
ARCHIVE = 'wellcomeopenres-3-15665-s0000.tgz'
CHAIN = {'tgz_bytes': 100400, 'tgz_sha256': 'cab3499b99823ffd3bafbf2f2038637a3980493519b0a15f5b95eeeffe506053',
    'member': '1eeb440b-4da4-4d1d-98ed-69c6e760942e.docx', 'docx_bytes': 118373,
    'docx_sha256': '04a1d1fb8bcd8d0400e904e058e5ef487dc5766c8825a9e32889886ca3fe7a61',
    'XML_bytes': 178668, 'XML_sha256': '154452e4a54b3ca932606501ee930be413a6ab8de43d85741b49c69a3f367e1d',
    'XML_CRC32': 949156884, 'ZIP_entries': 13}
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math}'
BLOCKED = {W+name for name in ('tbl', 'fldSimple', 'instrText', 'drawing', 'pict', 'object', 'altChunk', 'del', 'moveFrom')}
BLOCKED.add('http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent')
MAX_XML = 262144
MAX_MATH = 16384


def need(condition, message):
    if not condition: raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode('utf-8')


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def load_xml(compressed, expected):
    """Bounded RAM-only decoding of the authenticated single-member chain."""
    need(type(compressed) is bytes and len(compressed) == expected['tgz_bytes']
        and sha(compressed) == expected['tgz_sha256'], 'TGZ identity')
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as archive:
        expanded = archive.read(MAX_XML+1)  # Reading to EOF verifies gzip CRC/length.
    need(len(expanded) <= MAX_XML and len(expanded) % 512 == 0, 'Tar expansion bound')
    member = tarfile.TarInfo.frombuf(expanded[:512], encoding='utf-8', errors='strict')
    need(member.isreg() and member.name == expected['member']
        and member.size == expected['docx_bytes'], 'Single registered DOCX member')
    end = 512+member.size; padded_end = end+(-member.size % 512)
    need(len(expanded) >= padded_end+1024 and not any(expanded[end:]), 'Tar padding and two end blocks')
    package = expanded[512:end]
    need(sha(package) == expected['docx_sha256'], 'DOCX identity')
    with zipfile.ZipFile(io.BytesIO(package)) as document:
        names = document.namelist()
        need(names.count('word/document.xml') == 1
            and ('ZIP_entries' not in expected or len(names) == expected['ZIP_entries']), 'Selected XML unique')
        entry = document.getinfo('word/document.xml')
        need(entry.compress_type == 8 and not entry.flag_bits & 1 and not entry.is_dir()
            and entry.file_size == expected['XML_bytes'] <= MAX_XML
            and ('XML_CRC32' not in expected or entry.CRC == expected['XML_CRC32']), 'Registered XML entry')
        with document.open(entry) as stream:
            payload = stream.read(MAX_XML+1)
            need(not stream.read(1), 'Selected XML EOF')
    need(len(payload) == expected['XML_bytes'] and sha(payload) == expected['XML_sha256'], 'XML identity and CRC')
    return payload


def short_name(name):
    for namespace, prefix in ((W, 'w:'), (M, 'm:'), ('http://www.w3.org/XML/1998/namespace}', 'xml:')):
        if name.startswith(namespace): return prefix+name[len(namespace):]
    return name


def scan_math(payload, selected=None):
    """First pass never installs a text callback; second pass collects only approved roots."""
    need(type(payload) is bytes and len(payload) <= MAX_XML, 'XML byte bound')
    parser = xml.parsers.expat.ParserCreate(namespace_separator='}')
    stack = []; paragraph = None; field_depth = 0; active = None; nodes = []
    roots = []; root_number = 0; trees = []
    counts = {'direct_body_paragraphs': 0, 'table_subtrees_skipped': 0,
        'permitted_math_elements': {'oMath': 0, 'oMathPara': 0}, 'blocked_math_roots': 0, 'exported_math_roots': 0}
    def reject(*_): raise ValueError('DTD and entities forbidden')
    parser.StartDoctypeDeclHandler = reject
    parser.EntityDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    def start(tag, attributes):
        nonlocal paragraph, field_depth, active, root_number
        stack.append(tag); need(len(stack) <= 32, 'XML depth bound')
        if len(stack) == 1: need(tag == W+'document', 'Word document root')
        if tag == W+'tbl': counts['table_subtrees_skipped'] += 1
        if stack == [W+'document', W+'body', W+'p']:
            counts['direct_body_paragraphs'] += 1
            paragraph = counts['direct_body_paragraphs']; field_depth = 0
        blocked = any(name in BLOCKED for name in stack) or W+'p' in stack[3:]
        if active is not None and (blocked or tag == W+'fldChar'): active['blocked'] = True
        if paragraph is not None and not blocked and tag == W+'fldChar':
            kind = attributes.get(W+'fldCharType')
            if kind == 'begin': field_depth += 1
            elif kind == 'end':
                need(field_depth > 0, 'Unbalanced field'); field_depth -= 1
            elif kind == 'separate': need(field_depth > 0, 'Unbalanced field')
            else: raise ValueError('Unknown field marker')
        permitted = paragraph is not None and not blocked and field_depth == 0
        if tag in (M+'oMath', M+'oMathPara') and permitted:
            if active is None:
                root_number += 1
                active = {'ordinal': root_number, 'paragraph': paragraph, 'line': parser.CurrentLineNumber,
                    'depth': len(stack), 'blocked': False, 'elements': {'oMath': 0, 'oMathPara': 0}}
            active['elements'][tag[len(M):]] += 1
        if active is not None and selected is not None and active['ordinal'] in selected:
            node = {'tag': short_name(tag), 'attributes': [[short_name(key), value] for key, value in sorted(attributes.items())], 'content': []}
            if nodes: nodes[-1]['content'].append(node)
            nodes.append(node)
    def end(tag):
        nonlocal paragraph, active
        if active is not None and selected is not None and active['ordinal'] in selected:
            node = nodes.pop()
            if not nodes: trees.append({'ordinal': active['ordinal'], 'paragraph': active['paragraph'],
                'source_line': active['line'], 'tree': node})
        if active is not None and len(stack) == active['depth']:
            if active['blocked']: counts['blocked_math_roots'] += 1
            else:
                roots.append(active['ordinal']); counts['exported_math_roots'] += 1
                for name, count in active['elements'].items(): counts['permitted_math_elements'][name] += count
            active = None
        if stack == [W+'document', W+'body', W+'p']:
            need(field_depth == 0, 'Unclosed field'); paragraph = None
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
    need(not stack and counts['direct_body_paragraphs'] > 0, 'Direct-body coverage')
    return counts, roots, trees


def inspect_math(payload):
    counts, selected, _ = scan_math(payload)
    repeated_counts, repeated_roots, trees = scan_math(payload, set(selected))
    need(counts == repeated_counts and selected == repeated_roots and len(trees) == len(selected), 'Two-pass coverage')
    publication = encoded(trees); complete = len(publication) <= MAX_MATH
    return {'passed': complete, 'failure': None if complete else {'type': 'MATH_PAYLOAD_CAP'},
        'counts': counts, 'math': trees if complete else None,
        'math_payload_bytes': len(publication), 'math_payload_sha256': sha(publication),
        'ordinary_paragraph_text_collected': False, 'table_text_collected': False,
        'equations_interpreted': False, 'external_fetch_calls': 0}


def authenticate(plan):
    need(set(plan['input_sha256']) == set(INPUTS), 'Exact selected public inputs')
    for name, expected in plan['input_sha256'].items():
        path = ROOT/name
        need(not path.is_symlink() and path.resolve() == path and path.is_file()
            and sha(path.read_bytes()) == expected, 'Input changed: '+name)
    need(all(plan['input_sha256'][name] == expected for name, expected in FIXED.items()), 'Fixed public identities')


def source_evidence():
    """Selected public links only; no ancestry walk or opaque artifact APIs."""
    access, structure, methods, review, closure = (read(name) for name in (A_RESULT, B1_RESULT, B2_RESULT, B2_REVIEW, B2_CLOSURE))
    need(all(row['passed'] is True for row in (access, structure, methods, review)), 'Accepted A/B1/B2')
    need(structure['input_sha256'][A_RESULT] == FIXED[A_RESULT]
        and read(B2_PLAN)['input_sha256'][B1_RESULT] == FIXED[B1_RESULT]
        and methods['protocol_sha256'] == FIXED[B2_PLAN] and review['result_sha256'] == FIXED[B2_RESULT]
        and review['Methods_completed'] is True and review['Methods_paragraphs_independently_replayed'] == 25
        and closure['preservation_passed'] is True and closure['independent_replay_passed'] is True, 'Selected accepted chain')
    for name in (B2_PLAN, B2_RESULT, B2_REVIEW):
        need(closure['entries'][name]['sha256'] == FIXED[name], 'B2 closure selected linkage')
    xml = methods['Methods']; index = structure['DOCX_index']
    need(xml['XML_bytes'] == CHAIN['XML_bytes'] and xml['XML_sha256'] == CHAIN['XML_sha256']
        and xml['paragraphs'] == 25 and xml['table_subtrees_skipped'] == 13
        and xml['selected_XML_CRC_verified'] is True
        and index['package_sha256'] == structure['source_member_sha256'][ARCHIVE] == CHAIN['docx_sha256']
        and index['package_bytes'] == CHAIN['docx_bytes'], 'TGZ DOCX XML public descriptors')
    selected = [row for row in index['selected_entries'] if row[0] == 'word/document.xml']
    need(len(selected) == 1 and selected[0][2:7] == [8, 6, CHAIN['XML_CRC32'], 15337, CHAIN['XML_bytes']], 'Selected XML entry descriptor')
    archive = [row for row in access['archive_results'] if row['name'] == ARCHIVE]
    need(len(archive) == 1 and archive[0]['bytes'] == CHAIN['tgz_bytes']
        and archive[0]['sha256'] == CHAIN['tgz_sha256'], 'Accepted outer container')
    return access['private_journal']


def source_bytes(expected):
    """Hash all four source files; decode only the fixed Methods container later."""
    directory = CACHE.lstat()
    need(expected['path'] == str(CACHE) and CACHE.resolve() == CACHE and not CACHE.is_symlink() and stat.S_ISDIR(directory.st_mode)
        and directory.st_uid == 1000 and stat.S_IMODE(directory.st_mode) == 0o700, 'Owned source directory')
    names = {'wellcomeopenres-3-15665-s0005.tgz', 'wellcomeopenres-3-15665-s0006.tgz', ARCHIVE, 'inventory.json'}
    need({path.name for path in CACHE.iterdir()} == set(expected['files']) == names, 'Four retained sources')
    logical = directory.st_size; allocated = directory.st_blocks*512; compressed = None
    for name, record in expected['files'].items():
        path = CACHE/name; info = path.lstat()
        need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == 1000
            and stat.S_IMODE(info.st_mode) == 0o600 and info.st_size == record['bytes'] <= 1048576
            and info.st_blocks*512 == record['allocated_bytes'], 'Retained source metadata')
        payload = path.read_bytes(); need(sha(payload) == record['sha256'], 'Retained source bytes')
        logical += info.st_size; allocated += info.st_blocks*512
        if name == ARCHIVE: compressed = payload
    need(logical == expected['logical_bytes'] and allocated == expected['allocated_bytes'], 'Source directory-inclusive totals')
    return compressed


def resources(prelaunch=False):
    policy = read(POLICY)
    present = {name: (ROOT/name).stat().st_size for name in FILES if (ROOT/name).is_file()}
    forecast = sum(present.values()) + sum(max(0, cap-present.get(name, 0)) for name, cap in OUTPUT_CAPS.items())
    forecast += max(0, 5120-sum(present.get(name, 0) for name in (PLAN, PEER)))
    need(sum(present.get(name, 0) for name in (SELF, TEST, DOCUMENT)) <= 32768
        and sum(present.get(name, 0) for name in (PLAN, PEER)) <= 5120
        and forecast <= 65536 and all(present.get(name, 0) <= cap for name, cap in OUTPUT_CAPS.items()), 'Whole math phase cap')
    future = sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future += policy['reserved_future_output_bytes'] + sum(policy['new_private_caches'].values())
    memory = next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining'] <= policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-future >= policy['minimum_filesystem_free_bytes']
        and memory >= (7516192768 if prelaunch else 6442450944)
        and usage.ru_maxrss*1024 <= 268435456 and usage.ru_utime+usage.ru_stime < 15, 'Resource envelope')
    return {'phase_bytes_plus_pending': forecast, 'MemAvailable_bytes': memory, 'reserved_remaining_bytes': future}


def finish_checks(report, check):
    """Preserve the original failure and check frozen sources after either outcome."""
    report['private_files_unchanged'] = False
    try:
        check(); report['private_files_unchanged'] = True
    except Exception as error:
        report['passed'] = False
        report['final_check_failure'] = {'type': type(error).__name__, 'detail': str(error)[:100]}
        if report['failure'] is None: report['failure'] = report['final_check_failure']


def new_report(plan_sha, peer_sha, pins):
    return {'schema': PHASE+'_result', 'passed': False, 'failure': None,
        'protocol_sha256': plan_sha, 'peer_sha256': peer_sha, 'input_sha256': pins,
        'source_chain': CHAIN, 'math_audit': None, 'private_files_unchanged': False,
        'HTTP_calls': 0, 'extracted_files': 0, 'new_private_bytes': 0,
        'tables_or_fit_values_decoded': 0, 'equations_interpreted': False, 'parameter_adoption': False}


def publication_bytes(report):
    """Publish the whole array or an explicit failed receipt, never a subset."""
    candidate = encoded(report)
    if len(candidate) <= OUTPUT_CAPS[RESULT]: return candidate
    reduced = dict(report, passed=False, failure={'type': 'RESULT_CAP'},
        full_candidate_bytes=len(candidate), full_candidate_sha256=sha(candidate))
    if report['math_audit'] is not None:
        reduced['math_audit'] = dict(report['math_audit'], math=None, publication_omitted=True)
    publication = encoded(reduced)
    need(len(publication) <= OUTPUT_CAPS[RESULT], 'Bounded false result cap')
    return publication


def main(plan_sha, peer_sha):
    started = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    def expired(*_): raise TimeoutError('METHODS_MATH_WALL')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.001, started+25-time.monotonic()))
    need(sha((ROOT/PLAN).read_bytes()) == plan_sha and sha((ROOT/PEER).read_bytes()) == peer_sha, 'Frozen plan and peer')
    plan, peer = read(PLAN), read(PEER)
    need(plan['schema'] == PHASE and plan['status'] == 'FROZEN' and plan['phase_files'] == list(FILES)
        and plan['maximum_complete_bytes'] == 65536 and encoded(plan['source_chain']) == encoded(CHAIN)
        and plan['math_payload_maximum_bytes'] == MAX_MATH and peer['passed'] is True
        and peer['protocol_sha256'] == plan_sha, 'Registered math-only gate')
    authenticate(plan); resources(prelaunch=True); expected = source_evidence()
    need(not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'Fresh result')
    report = new_report(plan_sha, peer_sha, plan['input_sha256'])
    try:
        payload = load_xml(source_bytes(expected), CHAIN)
        audit = inspect_math(payload)
        need(audit['counts']['direct_body_paragraphs'] == 25
            and audit['counts']['table_subtrees_skipped'] == 13, 'Prior structural coverage')
        report.update(passed=audit['passed'], failure=audit['failure'], math_audit=audit)
        need(time.monotonic()-started < 25, 'Work deadline')
    except Exception as error:
        report.update(passed=False, failure={'type': type(error).__name__, 'detail': str(error)[:100]})
    # Restore the whole deadline before fallible final preservation work.
    signal.setitimer(signal.ITIMER_REAL, max(.001, started+30-time.monotonic()))
    def final_checks():
        authenticate(plan); source_bytes(expected); resources()
        need(time.monotonic()-started < 30, 'Whole wall')
    finish_checks(report, final_checks)
    report['elapsed_seconds'] = time.monotonic()-started
    publication = publication_bytes(report)
    descriptor = os.open(ROOT/RESULT, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        need(stream.write(publication) == len(publication), 'Complete publication'); stream.flush(); os.fsync(stream.fileno())
    passed = json.loads(publication)['passed']
    print(json.dumps({'passed': passed, 'result_sha256': sha(publication)}))
    return passed


if __name__ == '__main__':
    need(len(sys.argv) == 3, 'Use PLAN_SHA PEER_SHA')
    raise SystemExit(0 if main(*sys.argv[1:]) else 1)
