"""Synthetic selected-section proofs only; no archived/private record reads."""
from pathlib import Path
import hashlib
import importlib.util
import json
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('isoforms_test_subject',
    ROOT/'scripts/derive_unisave_historical_isoforms_v2.py')
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)
AA = 'ACDEFGHIKLMN'
EXPECTED = {'accession': 'P60484', 'name': 'MOCK_HUMAN', 'entryVersion': 166,
    'sequenceVersion': 1, 'requested_isoforms': ['P60484-2']}


def old_feature(identifier='VSP_000001', start='2', end='3', note='CD -> TT (in isoform Target)'):
    pieces = textwrap.wrap(note, 41, break_long_words=True, break_on_hyphens=False)
    lines = ['FT   '+f"{'VAR_SEQ':<8} "+f'{start:>6} {end:>6}'+'       '+pieces[0]]
    lines += ['FT'+' '*32+part for part in pieces[1:]]
    return lines+['FT'+' '*32+'/FTId='+identifier+'.']


def new_feature(identifier='VSP_000001', start='2', end='3', note='CD -> TT (in isoform Target)'):
    return ['FT   VAR_SEQ'.ljust(21)+start+'..'+end,
        'FT'.ljust(21)+'/note="'+note+'"',
        'FT'.ljust(21)+'/evidence="ECO:0000303|PubMed:1"',
        'FT'.ljust(21)+'/id="'+identifier+'"']


def record(features=None, sequence=AA, choice='VSP_000001', target='P60484-2', eol='\n'):
    lines = ['ID   MOCK_HUMAN Reviewed; '+str(len(sequence))+' AA.', 'AC   P60484;',
        'DT   01-JAN-2000, integrated into UniProtKB/Swiss-Prot.',
        'DT   01-JAN-2000, sequence version 1.', 'DT   12-APR-2017, entry version 166.',
        'CC   -!- ALTERNATIVE PRODUCTS:',
        'CC       Event=Alternative splicing; Named isoforms=2;',
        'CC         Name=Canonical; IsoId=P60484-1; Sequence=Displayed;',
        'CC         Name=Target; Synonyms=Literal name; IsoId='+target+'; Sequence='+choice+';',
        'CC         Note=Unchanged annotation;',
        'CC   -!- FUNCTION: UNSELECTED SECRET', 'XX   unselected payload']
    lines += features if features is not None else old_feature()
    lines += ['SQ   SEQUENCE   '+str(len(sequence))+' AA;  1 MW;  0000000000000000 CRC64;',
        '     '+sequence, '//']
    return (eol.join(lines)+eol).encode()


def seq_hash(sequence): return hashlib.sha256(sequence.encode()).hexdigest()


@pytest.mark.parametrize('builder', [old_feature, new_feature])
def test_old_and_new_selected_grammar_reconstruct_the_same_exact_identity(builder):
    raw = record(builder())
    report = worker.derive_identity(raw, EXPECTED)
    derived = report['isoforms'][0]
    assert report['all_requested_identities_resolved'] is True
    assert derived['status'] == 'resolved'
    assert derived['sequence']['sequence_sha256'] == seq_hash('ATTEFGHIKLMN')
    assert derived['sequence']['aa_count'] == 12
    assert sum(derived['sequence']['aa_composition'].values()) == 12
    assert report['displayed_sequence']['sequence_sha256'] == seq_hash(AA)
    assert derived['annotation']['Name'] == 'Target'
    assert derived['annotation']['Synonyms'] == 'Literal name'
    assert derived['annotation']['Note'] == 'Unchanged annotation'
    assert 'sequence_body' not in json.dumps(report)


def test_exact_line_hashes_keep_delimiters_but_skip_unapproved_sections():
    raw = record(eol='\r\n'); lines = raw.splitlines(keepends=True)
    report = worker.derive_identity(raw, EXPECTED)
    selected = report['selected_lines']
    assert selected == [[number, hashlib.sha256(lines[number-1]).hexdigest()] for number, sha in selected]
    assert all(b'UNSELECTED' not in lines[number-1] and not lines[number-1].startswith(b'XX')
        for number, sha in selected)
    projection = b''.join(lines[number-1] for number, sha in selected)
    assert report['selected_projection_sha256'] == hashlib.sha256(projection).hexdigest()
    assert worker.derive_identity(record(), EXPECTED)['selected_projection_sha256'] != report['selected_projection_sha256']


def test_simultaneous_nonoverlap_edits_use_original_coordinates():
    features = old_feature(start='1', end='1', note='A -> AAA (in isoform Target)')
    features += new_feature('VSP_000002', '9', '10', 'Missing (in isoform Target)')
    report = worker.derive_identity(record(features, choice='VSP_000002, VSP_000001'), EXPECTED)
    sequence = report['isoforms'][0]['sequence']
    assert sequence['sequence_sha256'] == seq_hash('AAACDEFGHIMN')
    assert sequence['aa_count'] == 12


@pytest.mark.parametrize('choice,status', [('External','external'), ('Not described','not_described'),
    ('VSP_999999','missing_vsp')])
def test_unresolved_annotations_do_not_choose_another_reference(choice, status):
    report = worker.derive_identity(record(choice=choice), EXPECTED)
    assert report['all_requested_identities_resolved'] is False
    assert report['isoforms'][0]['status'] == status and report['isoforms'][0]['sequence'] is None


def test_absent_target_and_displayed_target_are_explicit():
    absent = worker.derive_identity(record(target='P60484-3'), EXPECTED)
    assert absent['isoforms'][0]['status'] == 'absent'
    displayed = worker.derive_identity(record(choice='Displayed'), EXPECTED)
    assert displayed['isoforms'][0]['sequence']['sequence_sha256'] == seq_hash(AA)
    annotated = record().replace(b'Named isoforms=2;',b'Named isoforms=2; Comment=Literal global note;')
    assert worker.derive_identity(annotated,EXPECTED)['alternative_products']['comment'] == 'Literal global note'


def test_unreferenced_var_seq_prose_and_coordinates_remain_opaque():
    features = old_feature()+old_feature('VSP_999999','?','?',note='Unselected ☃ prose')
    assert worker.derive_identity(record(features),EXPECTED)['all_requested_identities_resolved'] is True
    with pytest.raises(worker.AuditError):
        worker.derive_identity(record(old_feature(note='Selected ☃ prose')),EXPECTED)


@pytest.mark.parametrize('features,choice', [
    (old_feature(start='<2'), 'VSP_000001'),
    (old_feature(start='2',end='?'), 'VSP_000001'),
    (old_feature(start='0'), 'VSP_000001'),
    (old_feature(end='99'), 'VSP_000001'),
    (old_feature(note='AA -> TT (in isoform Target)'), 'VSP_000001'),
    (old_feature()+new_feature('VSP_000002','3','4','DE -> AA (in isoform Target)'), 'VSP_000001, VSP_000002'),
    (old_feature()+old_feature(), 'VSP_000001'),
    (old_feature(), 'VSP_000001, VSP_000001'),
    (old_feature(note='unknown grammar'), 'VSP_000001')])
def test_fuzzy_wrong_segment_duplicate_overlap_or_unknown_edits_fail_closed(features, choice):
    with pytest.raises(worker.AuditError): worker.derive_identity(record(features, choice=choice), EXPECTED)


def test_long_wrapped_old_replacement_and_new_quoted_continuation():
    replacement = 'A'*60
    old = old_feature(start='1',end='1',note='A -> '+replacement+' (in isoform Target)')
    assert worker.derive_identity(record(old),EXPECTED)['isoforms'][0]['sequence']['sequence_sha256'] == seq_hash(replacement+AA[1:])
    new = ['FT   VAR_SEQ'.ljust(21)+'1', 'FT'.ljust(21)+'/note="A -> '+replacement[:20],
        'FT'.ljust(21)+replacement[20:]+' (in isoform Target)"', 'FT'.ljust(21)+'/id="VSP_000001"']
    assert worker.derive_identity(record(new),EXPECTED)['isoforms'][0]['sequence']['sequence_sha256'] == seq_hash(replacement+AA[1:])


@pytest.mark.parametrize('replacement', [
    (b'entry version 166.',b'entry version 167.'),
    (b'AC   P60484;',b'AC   P23443;'),
    (b'SQ   SEQUENCE   12 AA;',b'SQ   SEQUENCE   11 AA;'),
    (b'     ACDEFGHIKLMN',b'     ACDEFGHIKLMX'),
    (b'Name=Target;',b'Name=Target; Name=Duplicate;'),
    (b'IsoId=P60484-2;',b'IsoId=P60484-1;'),
    (b'//\n',b'//garbage\n')])
def test_record_identity_lengths_symbols_or_duplicate_ids_fail(replacement):
    with pytest.raises(worker.AuditError): worker.derive_identity(record().replace(*replacement),EXPECTED)


def test_contract_profile_are_lazy_constants_with_no_new_private_writes():
    assert len(worker.INPUTS) == 10 and len(worker.PHASE_FILES) == 12
    assert worker.profile_contract()['new_private_bytes'] == 0
    assert worker.contracts()['requested_isoforms'] == {'P60484':['P60484-2'],'P23443':['P23443-3','P23443-5']}


def test_saved_wrapper_binds_metadata_and_opaque_utf8_before_selected_parsing():
    metadata = {key:EXPECTED[key] for key in ('accession','name','entryVersion','sequenceVersion')}
    content = 'synthetic opaque Ω'
    captured = {'accession':'P60484','metadata_record_sha256':worker.contract_digest(metadata),
        'opaque_capture':{'content_utf8_bytes':len(content.encode()),'content_utf8_sha256':seq_hash(content)}}
    raw = json.dumps({'results':[{**metadata,'content':content}]}).encode()
    payload,expected = worker.decode_parent(raw,captured)
    assert payload == content.encode() and expected['requested_isoforms'] == ['P60484-2']
    changed = {**captured,'metadata_record_sha256':'0'*64}
    with pytest.raises(worker.AuditError): worker.decode_parent(raw,changed)
    wrong_content = {**captured,'opaque_capture':{**captured['opaque_capture'],'content_utf8_sha256':'0'*64}}
    with pytest.raises(worker.AuditError): worker.decode_parent(raw,wrong_content)


def test_bounded_result_retains_a_late_guard_failure_and_cap_failure(tmp_path):
    path = tmp_path/'result.json'; calls = []
    def failing_guard(pending):
        calls.append(pending); raise worker.AuditError('MOCK_FINAL_FLOOR')
    report = worker.write_result(path,{'passed':True},failing_guard)
    assert len(calls) == 1 and report['passed'] is False
    assert json.loads(path.read_bytes())['final_check_failure']['code'] == 'MOCK_FINAL_FLOOR'
    with pytest.raises(FileExistsError): worker.write_result(path,{'passed':False},failing_guard)
    capped = worker.write_result(tmp_path/'cap.json',{'schema':'synthetic','passed':False,'huge':'X'*17000},failing_guard)
    assert capped['passed'] is False and capped['failure']['code'] == 'RESULT_CAP'
    assert capped['candidate_bytes'] > 16384 and len(calls) == 1


def test_all_three_fixture_files_are_authenticated_before_any_interpretation(tmp_path):
    directory = tmp_path/'fixture'; directory.mkdir(mode=0o700)
    files = {}
    for name in ('P60484_v166.json','P23443_v182.json','inventory.json'):
        path = directory/name; path.write_bytes(b'opaque fixture'); path.chmod(0o600)
        status = path.stat()
        files[name] = {'bytes':status.st_size,'allocated_bytes':status.st_blocks*512,'sha256':seq_hash('opaque fixture')}
    status = directory.stat()
    expected = {'files':files,'logical_bytes':status.st_size+sum(item['bytes'] for item in files.values()),
        'allocated_bytes':status.st_blocks*512+sum(item['allocated_bytes'] for item in files.values())}
    assert worker.private_snapshot(directory,expected) == expected
    (directory/'inventory.json').write_bytes(b'changed prefix')
    with pytest.raises(worker.AuditError): worker.private_snapshot(directory,expected)


@pytest.mark.parametrize('builder',[old_feature,new_feature])
@pytest.mark.parametrize('note,expected',[
    ('Missing (in isoform 2). {ECO:0000303|PubMed:14702039}.','AEFGHIKLMN'),
    ('CD -> TT (in isoform alpha). {ECO:0000305}.','ATTEFGHIKLMN'),
    ('Missing (in isoform Target) {ECO:0000305}.','AEFGHIKLMN'),
    ('CD -> TT (in isoform Target) {ECO:0000305}.','ATTEFGHIKLMN')])
def test_suffix_period_evidence_forms_preserve_literal_notes(builder,note,expected):
    report = worker.derive_identity(record(builder(note=note)),EXPECTED)
    target = report['isoforms'][0]
    assert report['schema'] == 'unisave_historical_isoform_identity_v2'
    assert target['features'][0]['note'] == note
    assert target['sequence']['sequence_sha256'] == seq_hash(expected)


@pytest.mark.parametrize('suffix',[
    ' (in isoform Target).. {ECO:0000305}.',
    ' (in isoform Target). {ECO:0000305}..',
    ' (in isoform Target). {ECO:{nested}}.',
    ' (in isoform Target). {ECO:unclosed.',
    ' (in isoform Target). {ECO:0000305}. trailing prose',
    ' (in isoform Target)..'])
@pytest.mark.parametrize('prefix',['Missing','CD -> TT'])
def test_malformed_annotation_suffix_is_not_repaired(prefix,suffix):
    feature = {'VSP':'VSP_000001','grammar':'old','start':2,'end':3,'note':prefix+suffix,'evidence':None}
    with pytest.raises(worker.AuditError): worker.apply_features(AA,[feature])
