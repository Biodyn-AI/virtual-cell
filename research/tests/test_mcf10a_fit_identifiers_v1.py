"""Synthetic rows/journals only; no accepted identifiers or fit outcomes."""
import importlib.util
import io
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('fitids',ROOT/'scripts/inspect_mcf10a_fit_identifiers_v1.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


def reference(rows):
    return io.BytesIO(b''.join(w.encoded({'row':n,'values':[p,g,'approved Description POISON']})
        for n,(p,g) in enumerate(rows,1)))


def progress():return {'rows_written':0,'rows_matched':0,'comparison_completed':False}


def test_all_literal_ID_strings_preserved_before_matching_without_numeric_conversion(tmp_path):
    rows=[{'row':1,'values':['P1-2','G;H','001','NaN']},
          {'row':2,'values':['P2',' G ','','']}, {'row':3,'values':['P1-2','G;H','001','NaN']}]
    kept=[];state=progress()
    w.match_rows(iter(rows),reference([('P1-2','G;H'),('P2',' G '),('P1-2','G;H')]),kept.append,state,3)
    assert kept==rows and state['rows_written']==state['rows_matched']==3
    assert 'Description' not in str(kept)
    path=tmp_path/'rows.jsonl';path.write_bytes(b''.join(w.encoded(row) for row in kept))
    assert w.id_counts(path)=={'block_A_distinct_strings':2,'block_B_distinct_strings':2,'distinct_id_pairs':2,'equal_id_rows':1}


def test_complete_mismatch_row_is_retained_as_failure_evidence():
    row={'row':1,'values':['P1','WRONG','A','B']};kept=[];state=progress()
    with pytest.raises(w.FitError,match='B2_ROW_MISMATCH'):
        w.match_rows(iter([row]),reference([('P1','GENE')]),kept.append,state,1)
    assert kept==[row] and state['rows_written']==1 and state['rows_matched']==0
    assert state['comparison_completed'] is False


@pytest.mark.parametrize('old,expected,code',[(b'',1,'B2_REFERENCE_EOF'),
    (b'not JSON\n',1,'B2_ROW_FORMAT'),(reference([('P','G'),('P2','G')]).getvalue(),1,'B2_REFERENCE_EXTRA'),
    (reference([('P','G')]).getvalue(),2,'ROW_TOTAL')])
def test_both_EOF_and_expected_population_are_required(old,expected,code):
    state=progress();kept=[]
    with pytest.raises(w.FitError,match=code):
        w.match_rows(iter([{'row':1,'values':['P','G','A','B']}]),io.BytesIO(old),kept.append,state,expected)
    assert state['comparison_completed'] is False


def test_held_byte_projector_decodes_only_four_allowed_source_columns(monkeypatch):
    # Hash-authenticated helper import only; all stream bytes are manufactured.
    helper=w.load_helper(w.B2_WORKER)
    cells=[b'\xffOUTCOME']*31
    for index,value in zip([0,1,3,17],[b'P-2',b'GENE',b'001',b'1e999']):cells[index]=value
    projected=list(helper.iter_identifier_rows(io.BytesIO(b'\t'.join(cells)+b'\n'),b'\t',31,[0,1,3,17]))
    assert projected==[{'row':1,'values':['P-2','GENE','001','1e999']}]
    cells[5]=b'"unterminated'
    with pytest.raises(ValueError):list(helper.iter_identifier_rows(io.BytesIO(b'\t'.join(cells)+b'\n'),b'\t',31,[0,1,3,17]))


def test_private_prefix_and_false_inventory_survive_identity_failure(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'PRIVATE',tmp_path/'private');writer=w.Journal();state=progress();failure=None
    try:
        w.match_rows(iter([{'row':1,'values':['P','G','A','B']},{'row':2,'values':['P2','BAD','C','D']}]),
            reference([('P','G'),('P2','G')]),writer.append,state,2)
    except w.FitError as error:failure=w.error_record(error)
    snapshot=writer.finish({'input_sha256':{}},'a'*64,'b'*64,state,failure)
    assert set(snapshot['files'])=={w.DATA_FILE,'inventory.json'}
    records=[json.loads(line) for line in (w.PRIVATE/w.DATA_FILE).read_bytes().splitlines()]
    assert len(records)==2 and state['rows_written']==2 and state['rows_matched']==1
    inventory=json.loads((w.PRIVATE/'inventory.json').read_bytes())
    assert inventory['failure']['code']=='B2_ROW_MISMATCH' and inventory['progress']==state


def test_journal_append_does_not_rehash_growing_prefix_and_cap_precedes_write(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'PRIVATE',tmp_path/'private');writer=w.Journal()
    monkeypatch.setattr(w,'digest',lambda _:pytest.fail('Quadratic prefix hash'))
    try:
        writer.append({'row':1,'values':['P','G','A','B']})
        before=(w.PRIVATE/w.DATA_FILE).stat().st_size
        with pytest.raises(w.FitError,match='JOURNAL_RESERVE'):writer.append({'row':2,'values':['x'*2097152]})
        assert (w.PRIVATE/w.DATA_FILE).stat().st_size==before
    finally:writer.close()


def test_profile_and_plan_are_lazy_and_have_no_B2_resultdoc_or_raws(monkeypatch):
    monkeypatch.setattr(w,'contracts',lambda:pytest.fail('Actual metadata activated'))
    profile=w.profile_contract()
    assert profile['positions']==[0,1,3,17] and profile['expected_rows']==9013
    assert profile['private_journal']['maximum_bytes']==2097152
    plan={**profile,'status':'DRAFT','metadata_contract_sha256':'a'*64,
        'input_sha256':dict.fromkeys(w.INPUTS,'b'*64),'phase_files':list(w.PHASE_FILES),'approval_sha256':{}}
    w.require_plan(plan,frozen=False)
    assert len(w.PHASE_FILES)==12 and len(w.INPUTS)==11
    with pytest.raises(ValueError):w.require_plan(plan)


def test_late_resource_failure_keeps_prefix_and_both_false_receipts(tmp_path,monkeypatch):
    (tmp_path/'results').mkdir();monkeypatch.setattr(w,'ROOT',tmp_path)
    monkeypatch.setattr(w,'PRIVATE',tmp_path/'private')
    plan={'input_sha256':{},'approval_sha256':{},'metadata_contract_sha256':'a'*64}
    protocol=tmp_path/'protocol.json';protocol.write_bytes(w.encoded(plan))
    for name in ('require_plan','authenticate','verify_approvals'):monkeypatch.setattr(w,name,lambda *a,**k:None)
    monkeypatch.setattr(w.os,'sched_setaffinity',lambda *a:None,raising=False)
    monkeypatch.setattr(w.resource,'setrlimit',lambda *a:None)
    monkeypatch.setattr(w,'contract_digest',lambda _:'a'*64)
    # Keep real journal accounting: only the two old-cache snapshots are fake.
    original_snapshot=w.snapshot
    monkeypatch.setattr(w,'snapshot',lambda path,*a,**k:original_snapshot(path,*a,**k) if path==w.PRIVATE
        else {'files':{},'logical_bytes':0,'allocated_bytes':0})
    monkeypatch.setattr(w,'contracts',lambda:{'source_cache':{'path':str(tmp_path/'old1'),'maximum_bytes':1,'files':{}},
        'B2_cache':{'path':str(tmp_path/'old2'),'maximum_bytes':1,'files':{}}})
    def inspect(metadata,journal,state):
        journal.append({'row':1,'values':['P','G','001','NaN']});state.update(rows_written=1,rows_matched=1)
    monkeypatch.setattr(w,'inspect',inspect)
    def guard(plan,extra=0,prelaunch=False):
        if extra:raise w.FitError('RESOURCE_LIMIT')
    monkeypatch.setattr(w,'resources',guard)
    assert w.run(protocol,w.digest(protocol))==1
    public=json.loads((tmp_path/w.RESULT).read_bytes());private=json.loads((w.PRIVATE/'inventory.json').read_bytes())
    assert public['failure']['code']==private['failure']['code']=='RESOURCE_LIMIT'
    assert public['passed'] is False and public['all4_source_and4_B2_files_unchanged_before_after'] is True
    assert public['private_journal']['files'][w.DATA_FILE]['bytes']>0
