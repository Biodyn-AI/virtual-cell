"""Saved-only selected historical isoform identities; no network or model calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import time

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'unisave_historical_isoforms_v2'
POLICY = 'results/resource_budget_phase_v75.json'
RESULT = 'results/unisave_historical_isoforms_v2.json'
PARENT_RESULT = 'results/unisave_historical_content_v1.json'
PARENT_CLOSURE = 'results/unisave_historical_content_preservation_v1.json'
PRIVATE = Path('/home/ubuntu/.cache/vhcell-unisave-historical-content-v1')
AUTHOR_FILES = ('scripts/derive_unisave_historical_isoforms_v2.py',
    'tests/test_unisave_historical_isoforms_v2.py', 'docs/UNISAVE_HISTORICAL_ISOFORMS_V2_PLAN.md')
ROOT_PRODUCER = 'code_history/review_unisave_historical_isoforms_root_v2.py'
SAVED_PRODUCER = 'code_history/review_unisave_historical_isoforms_saved_v2.py'
APPROVALS = ('results/unisave_historical_isoforms_root_review_v2.json',
    'results/unisave_historical_isoforms_prelaunch_review_v2.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER,
    'results/unisave_historical_isoforms_saved_review_v2.json',
    'models/unisave_historical_isoforms_draft_v2.json', 'models/unisave_historical_isoforms_v2.json',
    *APPROVALS, RESULT, 'results/unisave_historical_isoforms_preservation_v2.json')
FIXED_PINS = {POLICY:'9bad88019f744ad291defeb672a677a84a9851dca384faa9051140434746f7c6',
    PARENT_RESULT:'3d9065657846795015cc337c4b64e5769f9aa94bd74c6a9c82d02d5ff176a5a9',
    PARENT_CLOSURE:'6294fae72f2d622c7a73bd2c2bf8fb1b08762bbb5bd579ba9eb068373866dc50'}
PRIOR_RESULT = 'results/unisave_historical_isoforms_v1.json'
PRIOR_CLOSURE = 'results/unisave_historical_isoforms_preservation_v1.json'
FIXED_PINS.update({PRIOR_RESULT:'4089d19d8793d5a4159610b97ac94f80dcc72c0635577805c1cabd6831d61ffe',
    PRIOR_CLOSURE:'342c8a6b948fa4f2324e5200be53f356b4911b736b4d045fd446ae382a394b2b'})
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
TARGETS = {'P60484':['P60484-2'], 'P23443':['P23443-3','P23443-5']}
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
ANNOTATION_SUFFIX = r'(?:\s+\(.*\))?(?:(?:\.\s+|\s+)\{[^{}]*\})?\.?'
LIMITS = {'CPU_seconds':30, 'whole_wall_seconds':60, 'RSS_bytes':268435456,
    'prelaunch_MemAvailable_bytes':7516192768, 'live_MemAvailable_bytes':6442450944,
    'CPU_affinity':[0], 'core_limit':0}


class AuditError(ValueError):
    """Stable diagnostics contain no sequence or unselected record text."""
    def __init__(self, code): self.code = code; super().__init__(code)


def need(condition, code):
    if not condition: raise AuditError(code)


def encoded(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def contract_digest(value): return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(65536),b''): checksum.update(chunk)
    return checksum.hexdigest()


def strict_json(raw):
    def pairs(items):
        mapping = {}
        for key,value in items:
            need(key not in mapping,'JSON_DUPLICATE_KEY'); mapping[key] = value
        return mapping
    def invalid(value): raise AuditError('JSON_NUMBER')
    try: return json.loads(raw.decode('utf8'),object_pairs_hook=pairs,parse_float=invalid,parse_constant=invalid)
    except (UnicodeError,json.JSONDecodeError,RecursionError): raise AuditError('JSON_FORMAT') from None


def read(path):
    # Public resource receipts contain measured decimal seconds; their bytes are pinned.
    return json.loads(Path(path).read_bytes(),parse_constant=lambda value:(_ for _ in ()).throw(AuditError('JSON_NUMBER')))


def summary(sequence):
    need(bool(sequence) and set(sequence) <= set(ALPHABET),'ORDINARY_AMINO_ACIDS')
    return {'aa_count':len(sequence),'aa_composition':{letter:sequence.count(letter) for letter in ALPHABET},
        'sequence_sha256':hashlib.sha256(sequence.encode('ascii')).hexdigest()}


def alternative_products(lines):
    """Narrow semicolon grammar; unsupported free-text delimiters are not guessed."""
    joined = ' '.join(line[5:].strip() for line in lines)
    prefix = '-!- ALTERNATIVE PRODUCTS:'
    need(joined.startswith(prefix),'ALTERNATIVE_PRODUCTS_TOPIC')
    global_fields = {}; isoforms = []; current = None
    for token in joined[len(prefix):].split(';'):
        if not token.strip(): continue
        need('=' in token,'CC_TOKEN')
        key,value = token.strip().split('=',1); value = value.strip()
        need(bool(value),'CC_EMPTY_FIELD')
        if key in ('Event','Named isoforms','Comment'):
            need(current is None and key not in global_fields,'CC_GLOBAL_FIELD')
            global_fields[key] = value
        elif key == 'Name':
            current = {'Name':value}; isoforms.append(current)
        else:
            need(current is not None and key in ('Synonyms','IsoId','Sequence','Note') and key not in current,'CC_ISOFORM_FIELD')
            current[key] = value
    need('Event' in global_fields and re.fullmatch('[1-9][0-9]*',global_fields.get('Named isoforms','')),'CC_GLOBALS')
    need(int(global_fields['Named isoforms']) == len(isoforms),'NAMED_ISOFORM_COUNT')
    identifiers = set()
    for isoform in isoforms:
        need({'IsoId','Sequence'} <= set(isoform),'CC_REQUIRED_FIELDS')
        ids = [value.strip() for value in isoform['IsoId'].split(',')]
        need(all(re.fullmatch('[A-Z0-9]+-[1-9][0-9]*',value) for value in ids)
            and len(ids) == len(set(ids)) and not identifiers.intersection(ids),'DUPLICATE_OR_INVALID_ISOID')
        identifiers.update(ids); isoform['IsoId'] = ids
        choice = isoform['Sequence']
        need(choice in ('Displayed','External','Not described') or
            re.fullmatch(r'VSP_[0-9]+(?:,\s*VSP_[0-9]+)*',choice),'CC_SEQUENCE_GRAMMAR')
    return {'event':global_fields['Event'],'named_isoforms':len(isoforms),
        'comment':global_fields.get('Comment')},isoforms


def feature_identifier(lines):
    """Index identifier bytes only; unreferenced feature prose remains opaque."""
    identifiers = []
    for line in lines[1:]:
        old = re.fullmatch(rb'/FTId=(VSP_[0-9]+)\.',line[34:].strip())
        new = re.fullmatch(rb'/id="(VSP_[0-9]+)"',line[21:].strip())
        if old or new: identifiers.append((old or new)[1].decode('ascii'))
    return identifiers


def selected_feature(lines, identifier):
    """Only a referenced VAR_SEQ block is interpreted, in one explicit grammar."""
    first = lines[0]; need(first[5:13].strip() == 'VAR_SEQ','FEATURE_TYPE')
    if first[13:21] == ' '*8:
        grammar = 'new'; location = first[21:].strip()
        match = re.fullmatch(r'([1-9][0-9]*)(?:\.\.([1-9][0-9]*))?',location)
        need(match is not None,'EXACT_FEATURE_COORDINATES')
        start,end = int(match[1]),int(match[2] or match[1]); qualifiers = {}; active = None
        for line in lines[1:]:
            need(line[:21] == 'FT'+' '*19,'NEW_FT_CONTINUATION')
            value = line[21:].strip()
            opening = re.match(r'/([a-z_]+)="',value)
            if opening:
                need(active is None,'UNCLOSED_QUALIFIER')
                key = opening[1]
                need(key in ('id','note','evidence') and key not in qualifiers,'FEATURE_QUALIFIER')
                value = value[len(opening[0]):]; qualifiers[key] = ''; active = key
            else: need(active is not None,'ORPHAN_QUALIFIER_CONTINUATION')
            closed = value.endswith('"')
            fragment = value[:-1] if closed else value
            need('"' not in fragment,'QUALIFIER_QUOTE')
            separator = '' if not qualifiers[active] or active == 'evidence' or qualifiers[active].endswith('-') else ' '
            qualifiers[active] += separator+fragment
            if closed: active = None
        need(active is None and qualifiers.get('id') == identifier and 'note' in qualifiers,'FEATURE_REQUIRED_QUALIFIERS')
        note,evidence = qualifiers['note'],qualifiers.get('evidence')
    else:
        grammar = 'old'
        left,right = first[14:20].strip(),first[21:27].strip()
        need(re.fullmatch('[1-9][0-9]*',left) and re.fullmatch('[1-9][0-9]*',right),'EXACT_FEATURE_COORDINATES')
        start,end = int(left),int(right); note = first[34:].rstrip(); identifiers = []
        for line in lines[1:]:
            need(line[:34] == 'FT'+' '*32,'OLD_FT_CONTINUATION')
            value = line[34:].rstrip()
            if value.startswith('/FTId='):
                need(value == '/FTId='+identifier+'.','FEATURE_IDENTIFIER'); identifiers.append(identifier)
            else: note += ('' if note.endswith('-') else ' ')+value
        need(identifiers == [identifier],'FEATURE_IDENTIFIER'); evidence = None
    need(start <= end,'FEATURE_INTERVAL')
    return {'VSP':identifier,'grammar':grammar,'start':start,'end':end,'note':note,'evidence':evidence}


def apply_features(canonical, features):
    """Validate all original coordinates first; then assemble without shifted indices."""
    intervals = []; seen = set()
    for feature in features:
        start,end = feature['start'],feature['end']
        need(feature['VSP'] not in seen and 1 <= start <= end <= len(canonical),'FEATURE_RANGE_OR_DUPLICATE')
        seen.add(feature['VSP']); note = feature['note']
        deletion = re.fullmatch('Missing'+ANNOTATION_SUFFIX,note)
        replacement = re.fullmatch(r'([A-Z ]+) -> ([A-Z ]+?)'+ANNOTATION_SUFFIX,note)
        if deletion: inserted = ''
        else:
            need(replacement is not None,'EDIT_GRAMMAR')
            original,inserted = replacement[1].replace(' ',''),replacement[2].replace(' ','')
            need(original == canonical[start-1:end] and set(original+inserted) <= set(ALPHABET),'EDIT_ORIGINAL_SEGMENT')
        intervals.append((start-1,end,inserted))
    intervals.sort(); cursor = 0; pieces = []
    for start,end,inserted in intervals:
        need(start >= cursor,'OVERLAPPING_EDITS')
        pieces.extend((canonical[cursor:start],inserted)); cursor = end
    pieces.append(canonical[cursor:])
    return ''.join(pieces)


def derive_identity(content, expected):
    """Interpret only selected sections; all indices refer to immutable input lines."""
    need(type(content) is bytes and len(content) <= 131072,'CONTENT_BYTES')
    try: content.decode('utf8')
    except UnicodeError: raise AuditError('CONTENT_UTF8') from None
    raw_lines = content.splitlines(keepends=True)
    need(raw_lines and raw_lines[0].startswith(b'ID   '),'RECORD_ID')
    # Decode selected lines only. Unselected prose may contain arbitrary UTF8.
    def text(index):
        raw = raw_lines[index]
        body = raw[:-2] if raw.endswith(b'\r\n') else raw[:-1] if raw.endswith(b'\n') else raw
        try: return body.decode('ascii')
        except UnicodeError: raise AuditError('SELECTED_ASCII') from None
    selected = set(); ids = []; ac = []; dates = []; cc_blocks = []; ft_blocks = []; sq = []; residue_indices = []
    current_cc = None; current_ft = None; after_sq = False; terminator = None
    for index,raw in enumerate(raw_lines):
        tag = raw[:2]
        if terminator is not None:
            need(not raw.strip(),'TRAILING_RECORD_CONTENT'); continue
        if tag != b'CC': current_cc = None
        if tag != b'FT': current_ft = None
        if tag == b'//':
            need(text(index) == '//','EXACT_TERMINATOR')
            terminator = index; selected.add(index); continue
        if after_sq:
            need(raw.startswith(b'     '),'SEQUENCE_LINE'); residue_indices.append(index); selected.add(index); continue
        if tag == b'ID': ids.append(index); selected.add(index)
        elif tag == b'AC': ac.append(index); selected.add(index)
        elif tag == b'DT': dates.append(index); selected.add(index)
        elif tag == b'CC':
            if raw[5:8] == b'-!-':
                current_cc = [] if raw[9:].startswith(b'ALTERNATIVE PRODUCTS:') else None
                if current_cc is not None: cc_blocks.append(current_cc)
            if current_cc is not None: current_cc.append(index); selected.add(index)
        elif tag == b'FT':
            if raw[5:13].strip():
                current_ft = [] if raw[5:13].strip() == b'VAR_SEQ' else None
                if current_ft is not None: ft_blocks.append(current_ft)
            if current_ft is not None: current_ft.append(index)
        elif tag == b'SQ': sq.append(index); selected.add(index); after_sq = True
    need(terminator is not None and len(ids) == 1 and ac and len(dates) == 3 and len(sq) == 1,'RECORD_STRUCTURE')
    match = re.fullmatch(r'ID   (\S+)\s+Reviewed;\s+([1-9][0-9]*) AA\.',text(ids[0]))
    need(match is not None and match[1] == expected['name'],'ENTRY_NAME')
    declared_length = int(match[2]); accessions = []
    for index in ac:
        line = text(index); need(line.startswith('AC   ') and line.endswith(';'),'ACCESSION_LINE')
        accessions.extend(value.strip() for value in line[5:-1].split(';'))
    need(accessions and accessions[0] == expected['accession'] and len(set(accessions)) == len(accessions),'ACCESSION_IDENTITY')
    date_lines = [text(index)[5:] for index in dates]
    need(sum('integrated into UniProtKB/Swiss-Prot.' in line for line in date_lines) == 1
        and sum(re.fullmatch(r'.+, sequence version '+str(expected['sequenceVersion'])+r'\.',line) is not None for line in date_lines) == 1
        and sum(re.fullmatch(r'.+, entry version '+str(expected['entryVersion'])+r'\.',line) is not None for line in date_lines) == 1,'DATE_VERSION_IDENTITY')
    sq_match = re.fullmatch(r'SQ   SEQUENCE\s+([1-9][0-9]*) AA;.* CRC64;',text(sq[0]))
    need(sq_match is not None,'SQ_HEADER')
    canonical = ''.join(text(index)[5:].replace(' ','') for index in residue_indices)
    displayed = summary(canonical)
    need(displayed['aa_count'] == declared_length == int(sq_match[1]),'DISPLAYED_LENGTH')
    need(len(cc_blocks) == 1,'ALTERNATIVE_PRODUCTS_COUNT')
    alt,annotations = alternative_products([text(index) for index in cc_blocks[0]])
    feature_map = {}
    for block in ft_blocks:
        for identifier in feature_identifier([raw_lines[index].rstrip(b'\r\n') for index in block]):
            feature_map.setdefault(identifier,[]).append(block)
    isoforms = []
    for identifier in expected['requested_isoforms']:
        annotation = next((item for item in annotations if identifier in item['IsoId']),None)
        item = {'IsoId':identifier,'annotation':annotation,'features':[],'sequence':None,'status':'absent'}
        if annotation:
            choice = annotation['Sequence']
            if choice == 'Displayed': item.update(status='resolved',sequence=displayed)
            elif choice in ('External','Not described'): item['status'] = {'External':'external','Not described':'not_described'}[choice]
            else:
                references = [value.strip() for value in choice.split(',')]
                need(len(references) == len(set(references)),'DUPLICATE_VSP_REFERENCE')
                if any(reference not in feature_map for reference in references): item['status'] = 'missing_vsp'
                else:
                    for reference in references:
                        need(len(feature_map[reference]) == 1,'DUPLICATE_VSP_DEFINITION')
                        block = feature_map[reference][0]; selected.update(block)
                        item['features'].append(selected_feature([text(index) for index in block],reference))
                    item.update(status='resolved',sequence=summary(apply_features(canonical,item['features'])))
        isoforms.append(item)
    ordered = sorted(selected)
    return {'schema':'unisave_historical_isoform_identity_v2','accession':expected['accession'],
        'entryVersion':expected['entryVersion'],'sequenceVersion':expected['sequenceVersion'],
        'entry_name':match[1],'accessions':accessions,'date_lines':date_lines,
        'alternative_products':alt,'displayed_sequence':displayed,'isoforms':isoforms,
        'selected_lines':[[index+1,hashlib.sha256(raw_lines[index]).hexdigest()] for index in ordered],
        'selected_projection_sha256':hashlib.sha256(b''.join(raw_lines[index] for index in ordered)).hexdigest(),
        'all_requested_identities_resolved':all(item['status'] == 'resolved' for item in isoforms)}


def contracts():
    """Public constant descriptors only; no saved content/cache activation."""
    return {'schema':'unisave_historical_isoforms_contract_v2','requested_isoforms':TARGETS,
        'prior_failed_result_sha256':FIXED_PINS[PRIOR_RESULT],
        'prior_failed_closure_sha256':FIXED_PINS[PRIOR_CLOSURE],
        'parent_result_sha256':FIXED_PINS[PARENT_RESULT],'parent_closure_sha256':FIXED_PINS[PARENT_CLOSURE],
        'source_grammar':{'Biopython_commit':'9ac2729838c7fd86799936bbe91dd6c6411fdfe9',
            'Bio/SwissProt/__init__.py_sha256':'e6798061a95b2e8c14d5515c37f500b721f83e4610ffbbc21e74c6d056f0d33c',
            'manual_commit':'6019e47a4eb980796373fda7580875b59781606b',
            'help/alternative_products.md_sha256':'4c0b9ec8c9fb623a2431aa324acb38c953e25649ec81ab06c8a7a43c32416e8d',
            'help/var_seq.md_sha256':'b08dc863ec0a5fb4f193a5fe29bf228fe88130809ddd23fc95ce21b65e454c44'},
        'selection':'ID/AC/DT; single CC ALTERNATIVE PRODUCTS topic; only referenced VAR_SEQ blocks; SQ and displayed residues',
        'line_ledger':'1based original line number and SHA256 exact bytes including LF/CRLF; projection is concatenated selected bytes',
        'sequence_hash':'SHA256 uppercase ordinary20AA ASCII without whitespace/newline',
        'no_new_private_files':True,'no_network':True,'current_reference_comparison_performed':False}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':196608,'maximum_result_bytes':16384,
        'independent_saved_review_maximum_bytes':40960,'result_path':RESULT,'new_private_bytes':0,
        'read_only_private_journal':str(PRIVATE),'limits':dict(LIMITS),
        'scope':'Historical reference identity only, 2 displayed parent bodies and 3 exact requested IsoIds. No current-reference, paper FASTA, cell-usage, stock, model or experimental inference.'}


def require_plan(plan, frozen=True):
    need(all(plan.get(key) == value for key,value in profile_contract().items())
        and plan.get('status') in ('DRAFT','FROZEN') and plan.get('phase_files') == list(PHASE_FILES)
        and set(plan.get('input_sha256',{})) == set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}',str(plan.get('identity_contract_sha256',''))),'PLAN_CONTRACT')
    if frozen: need(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256',{})) == set(APPROVALS),'FROZEN_APPROVALS')


def verify_map(mapping):
    for name,checksum in mapping.items():
        path = ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and path.is_file()
            and not path.is_symlink() and path.resolve().is_relative_to(ROOT) and digest(path) == checksum,'PUBLIC_PIN_CHANGED')


def authenticate(plan):
    need(all(plan['input_sha256'].get(name) == value for name,value in FIXED_PINS.items()),'FIXED_INPUT_PINS')
    verify_map(plan['input_sha256'])
    failed = read(ROOT/PRIOR_RESULT); preserved = read(ROOT/PRIOR_CLOSURE)
    need(failed['passed'] is False and failed['audit_completed'] is False
        and failed['private_journal_unchanged'] is True
        and failed['failures'] == {parent:{'code':'EDIT_GRAMMAR'} for parent in TARGETS}
        and preserved['preservation_passed'] is True and preserved['source_stage_passed'] is False
        and preserved['independent_preservation_passed'] is True and preserved['independent_identity_replays'] == 0
        and preserved['result_sha256'] == FIXED_PINS[PRIOR_RESULT],'PRESERVED_V1_FAILURE')
    verify_map({name:entry['sha256'] for name,entry in preserved['entries'].items()})
    verify_map(failed['input_sha256']); verify_map(failed['approval_sha256'])
    closure = read(ROOT/PARENT_CLOSURE)
    need(closure['preservation_passed'] is True and closure['independent_replay_passed'] is True
        and closure['source_stage_passed'] is True and closure['result_sha256'] == FIXED_PINS[PARENT_RESULT]
        and closure['historical_content_interpreted'] is False,'ACCEPTED_OPAQUE_CLOSURE')
    verify_map({name:entry['sha256'] for name,entry in closure['entries'].items()})
    parent = read(ROOT/PARENT_RESULT)
    need(parent['passed'] is True and parent['inventory_finalized'] is True
        and parent['opaque_acquisition_passed'] is True and parent['historical_content_interpreted'] is False,'ACCEPTED_OPAQUE_RESULT')
    verify_map(parent['input_sha256']); verify_map(parent['approval_sha256'])


def verify_approvals(plan):
    verify_map(plan['approval_sha256'])
    need(all(read(ROOT/name)['passed'] is True for name in APPROVALS),'APPROVAL_PASSED')


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY)
    code = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = policy['open_phases'][PHASE]['maximum_complete_project_bytes']-code
    future += sum(row['remaining_bytes'] for name,row in policy['open_phases'].items() if name != PHASE)
    future += policy['reserved_future_output_bytes']
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF); free = shutil.disk_usage(ROOT).free
    reserve = sum(policy.get('new_private_caches',{}).values())
    need(0 <= code <= 196608 and project+future < policy['maximum_project_path_visible_bytes']
        and free-extra-future-reserve >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime < 30,'RESOURCE_LIMIT')
    return {'complete_phase_bytes_plus_pending':code,'project_bytes_plus_pending':project,
        'remaining_project_bytes':future,'reserved_private_bytes':reserve,'free_bytes_after_pending':free-extra,
        'MemAvailable_bytes':memory,'CPU_seconds':usage.ru_utime+usage.ru_stime}


def private_snapshot(directory, expected):
    """Authenticate every retained file before either approved content string opens."""
    status = directory.lstat()
    need(directory == directory.resolve() and not directory.is_symlink() and stat.S_ISDIR(status.st_mode)
        and status.st_uid == os.getuid() and stat.S_IMODE(status.st_mode) == 0o700,'PRIVATE_DIRECTORY')
    names = {'P60484_v166.json','P23443_v182.json','inventory.json'}
    need(set(expected['files']) == names and {path.name for path in directory.iterdir()} == names,'PRIVATE_NAMES')
    files = {}; logical,allocated = status.st_size,status.st_blocks*512
    for name in sorted(expected['files']):
        need(name in ('P60484_v166.json','P23443_v182.json','inventory.json'),'PRIVATE_FILENAME')
        path = directory/name; status = path.lstat()
        need(stat.S_ISREG(status.st_mode) and not path.is_symlink() and status.st_nlink == 1
            and status.st_uid == os.getuid() and stat.S_IMODE(status.st_mode) == 0o600,'PRIVATE_MODE')
        files[name] = {'bytes':status.st_size,'allocated_bytes':status.st_blocks*512,'sha256':digest(path)}
        logical += status.st_size; allocated += status.st_blocks*512
    snapshot = {'files':files,'logical_bytes':logical,'allocated_bytes':allocated}
    need(snapshot == expected,'PRIVATE_BYTES_CHANGED')
    return snapshot


def decode_parent(raw, captured):
    payload = strict_json(raw)
    need(type(payload) is dict and set(payload) == {'results'} and type(payload['results']) is list
        and len(payload['results']) == 1 and type(payload['results'][0]) is dict,'PARENT_JSON')
    row = payload['results'][0]
    need(type(row.get('content')) is str,'PARENT_CONTENT')
    metadata = {key:value for key,value in row.items() if key != 'content'}
    need(contract_digest(metadata) == captured['metadata_record_sha256'],'PARENT_METADATA')
    try: content = row['content'].encode('utf8')
    except UnicodeError: raise AuditError('CONTENT_UTF8') from None
    proof = captured['opaque_capture']
    need(len(content) == proof['content_utf8_bytes'] and hashlib.sha256(content).hexdigest() == proof['content_utf8_sha256'],'OPAQUE_CONTENT_BINDING')
    return content,{**metadata,'requested_isoforms':TARGETS[captured['accession']]}


def diagnostic(error):
    return {'code':error.code} if isinstance(error,AuditError) else {'code':'AUDIT_EXCEPTION','exception_type':type(error).__name__}


def write_result(path, report, final_guard):
    if report['passed']:
        try: final_guard(len(encoded(report)))
        except Exception as error: report.update(passed=False,final_check_failure=diagnostic(error))
    payload = encoded(report)
    if len(payload) > 16384:
        report = {key:report[key] for key in ('schema','protocol_sha256','identity_contract_sha256',
            'input_sha256','approval_sha256','private_journal_unchanged','audit_completed') if key in report}
        report.update(passed=False,failure={'code':'RESULT_CAP'},candidate_bytes=len(payload),
            candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload = encoded(report)
    need(len(payload) <= 16384,'BOUNDED_FAILURE_CAP')
    descriptor = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream: stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    return report


def run(protocol, expected_sha):
    started = time.monotonic(); os.umask(0o077)
    os.sched_setaffinity(0,{0}); resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    need(digest(protocol) == expected_sha,'PROTOCOL_DIGEST')
    plan = read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    need(contract_digest(contracts()) == plan['identity_contract_sha256'],'IDENTITY_CONTRACT')
    need(not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_RESULT')
    before_resources = resources(plan,prelaunch=True)
    report = {'schema':'unisave_historical_isoforms_result_v2','passed':False,'audit_completed':False,
        'all_requested_identities_resolved':False,'failure':None,'final_check_failure':None,
        'protocol_sha256':expected_sha,'identity_contract_sha256':plan['identity_contract_sha256'],
        'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'prior_failed_phase_passed':False,'prior_failed_result_sha256':FIXED_PINS[PRIOR_RESULT],
        'parents':{},'failures':{},'private_journal_unchanged':False,'all_public_pins_unchanged_after':False,
        'resources_before':before_resources,'current_reference_comparison_performed':False,
        'paper_FASTA_identity_validated':False,'cell_isoform_usage_inferred':False,
        'native_stock_identity_validated':False,'HTTP_requests':0,'new_private_files':0}
    expected = read(ROOT/PARENT_RESULT)['private_journal']; before = None
    def guard(extra=0):
        need(time.monotonic()-started < 60,'WHOLE_DEADLINE'); resources(plan,extra=extra)
    try:
        before = private_snapshot(PRIVATE,expected)
        captures = read(ROOT/PARENT_RESULT)['requests']
        need([item['accession'] for item in captures] == list(TARGETS),'PARENT_ORDER')
        for item in captures:
            guard()
            try:
                content,entry = decode_parent((PRIVATE/item['output']).read_bytes(),item)
                report['parents'][item['accession']] = derive_identity(content,entry)
            except Exception as error: report['failures'][item['accession']] = diagnostic(error)
        report['audit_completed'] = not report['failures'] and len(report['parents']) == 2
        report['all_requested_identities_resolved'] = report['audit_completed'] and all(
            item['all_requested_identities_resolved'] for item in report['parents'].values())
        report['passed'] = report['all_requested_identities_resolved']
        guard()
    except Exception as error: report.update(passed=False,failure=diagnostic(error))
    finally:
        try:
            need(before is not None and private_snapshot(PRIVATE,expected) == before,'PRIVATE_PRESERVATION')
            report['private_journal_unchanged'] = True
        except Exception as error: report.update(passed=False,private_preservation_failure=diagnostic(error))
        try:
            authenticate(plan); verify_approvals(plan); report['all_public_pins_unchanged_after'] = True
        except Exception as error: report.update(passed=False,public_preservation_failure=diagnostic(error))
    report['elapsed_seconds'] = time.monotonic()-started
    saved = write_result(ROOT/RESULT,report,lambda pending:(authenticate(plan),verify_approvals(plan),guard(pending)))
    print(json.dumps({'passed':saved['passed'],'result_sha256':digest(ROOT/RESULT)}))
    return saved['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True); parser.add_argument('--sha256',required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run(ROOT/args.run,args.sha256) else 1)
