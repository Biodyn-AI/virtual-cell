"""Manufactured literal rows only; accepted tables and fit outcomes stay closed."""
import importlib.util
import io
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('turn_labels',ROOT/'scripts/inspect_mcf10a_turn_labels_v1.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


def reference(rows):
    return io.BytesIO(b''.join(w.encoded({'row':n,'values':values}) for n,values in enumerate(rows,1)))


def progress():return {'rows_written':0,'rows_matched':0,'comparison_completed':False,'census_completed':False}


def test_full_literal_rows_are_saved_before_exact_all_four_B3_identity_checks(tmp_path):
    rows=[{'row':1,'values':['P-2','G;H','001',' A ','NaN','']},
        {'row':2,'values':['P2',' G ','2','001','3','NaN']}]
    state=progress();kept=[]
    w.match_rows(iter(rows),reference([['P-2','G;H','001','NaN'],['P2',' G ','2','3']]),kept.append,state,2)
    assert kept==rows and state['rows_written']==state['rows_matched']==2
    path=tmp_path/'rows.jsonl';path.write_bytes(b''.join(w.encoded(row) for row in rows))
    census=w.turn_census(path)
    assert census['block_A']['census']==[[' A ',1],['001',1]]
    assert census['block_B']['census']==[['',1],['NaN',1]]
    assert census['block_A']['semantic_sha256']==w.contract_digest([[' A ',1],['001',1]])


@pytest.mark.parametrize('slot',[0,1,2,4])
def test_identity_mismatch_row_is_retained_before_failure(slot):
    values=['P','G','idA','turnA','idB','turnB'];values[slot]='WRONG'
    row={'row':1,'values':values};kept=[];state=progress()
    with pytest.raises(w.FitError,match='B3_ROW_MISMATCH'):
        w.match_rows(iter([row]),reference([['P','G','idA','idB']]),kept.append,state,1)
    assert kept==[row] and state['rows_written']==1 and state['rows_matched']==0


@pytest.mark.parametrize('old,expected,code',[(b'',1,'B3_REFERENCE_EOF'),
    (b'not JSON\n',1,'B3_ROW_FORMAT'),
    (reference([['P','G','A','B'],['P2','G','C','D']]).getvalue(),1,'B3_REFERENCE_EXTRA'),
    (reference([['P','G','A','B']]).getvalue(),2,'ROW_TOTAL')])
def test_exact_population_and_both_stream_EOFs_are_required(old,expected,code):
    with pytest.raises(w.FitError,match=code):
        w.match_rows(iter([{'row':1,'values':['P','G','A','x','B','y']}]),io.BytesIO(old),lambda row:None,progress(),expected)


def write_labels(path,left,right):
    path.write_bytes(b''.join(w.encoded({'row':i,'values':['P','G','A',a,'B',b]})
        for i,(a,b) in enumerate(zip(left,right),1)))


def test_census_exports_all_or_none_per_block_including_literal_empty_strings(tmp_path):
    path=tmp_path/'rows';write_labels(path,['']*4,['x','y','x','y'])
    census=w.turn_census(path)
    assert census['block_A']['census']==[['',4]] and census['block_B']['census']==[['x',2],['y',2]]
    assert census['block_A']['rows']==4 and census['block_A']['census_exported'] is True
    values=[str(i) for i in range(33)];write_labels(path,values,values)
    census=w.turn_census(path)
    assert all(item['census'] is None and item['census_exported'] is False and item['distinct_strings']==33 for item in census.values())
    assert census['block_A']['semantic_sha256']==w.contract_digest(sorted([[v,1] for v in values],key=lambda item:item[0].encode()))


@pytest.mark.parametrize('label,allowed',[('x'*256,True),('x'*257,False),('\u03a9'*128,True),('\u03a9'*129,False)])
def test_census_field_limit_is_utf8_bytes_without_truncation(label,allowed,tmp_path):
    path=tmp_path/'rows';write_labels(path,[label],['other'])
    block=w.turn_census(path)['block_A']
    assert block['maximum_utf8_bytes']==len(label.encode()) and block['census_exported'] is allowed
    assert block['census']==([[label,1]] if allowed else None)


def test_held_projector_decodes_only_six_columns_and_checks_arity_first():
    helper=w.load_helper(w.B2_WORKER)
    cells=[b'\xffCLOSED']*31
    for index,value in zip([0,1,3,4,17,18],[b'P-2',b'G',b'idA',b' 001 ',b'idB',b'NaN']):cells[index]=value
    rows=list(helper.iter_identifier_rows(io.BytesIO(b'\t'.join(cells)+b'\n'),b'\t',31,[0,1,3,4,17,18]))
    assert rows==[{'row':1,'values':['P-2','G','idA',' 001 ','idB','NaN']}]
    cells=cells[:-1]
    with pytest.raises(ValueError):list(helper.iter_identifier_rows(io.BytesIO(b'\t'.join(cells)+b'\n'),b'\t',31,[0,1,3,4,17,18]))


def test_failed_prefix_inventory_preserves_literal_rows_without_duplicating_census(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'PRIVATE',tmp_path/'private');writer=w.Journal();state=progress();failure=None
    try:
        w.match_rows(iter([{'row':1,'values':['P','G','A','x','B','y']},
            {'row':2,'values':['P2','WRONG','C','z','D','w']}]),
            reference([['P','G','A','B'],['P2','G','C','D']]),writer.append,state,2)
    except w.FitError as error:failure=w.error_record(error)
    saved=writer.finish({'input_sha256':{}},'a'*64,'b'*64,state,failure)
    assert set(saved['files'])=={w.DATA_FILE,'inventory.json'}
    inventory=json.loads((w.PRIVATE/'inventory.json').read_bytes())
    assert inventory['failure']['code']=='B3_ROW_MISMATCH' and 'census' not in inventory
    assert len((w.PRIVATE/w.DATA_FILE).read_bytes().splitlines())==2


def test_public_overflow_drops_both_complete_lists_and_keeps_false_capture_receipt(tmp_path):
    path=tmp_path/'rows'
    # Both blocks obey32/256 individually, but escaped control strings exceed8K together.
    values=[chr(i+1)+'\x00'*255 for i in range(32)]
    write_labels(path,values,values)
    census=w.turn_census(path)
    assert all(item['census_exported'] for item in census.values())
    report={'schema':'synthetic','passed':True,'failure':None,'turn_census':census,'public_census_exported':True}
    public=w.bounded_result(report)
    assert public['passed'] is False and public['failure']['code']=='RESULT_CAP'
    assert public['public_census_exported'] is False and public['candidate_bytes']>8192
    assert all(item['census'] is None and item['census_exported'] is False for item in public['turn_census'].values())
    assert len(w.encoded(public))<=8192


def test_profile_is_lazy_with_fresh_paths_and_no_numeric_classification(monkeypatch):
    monkeypatch.setattr(w,'contracts',lambda:pytest.fail('Actualmetadata activation'))
    profile=w.profile_contract()
    assert profile['positions']==[0,1,3,4,17,18] and profile['expected_rows']==9013
    assert profile['private_journal']['path']=='/home/ubuntu/.cache/vhcell-mcf10a-turn-labels-v1'
    assert profile['private_journal']['maximum_bytes']==2097152 and len(w.PHASE_FILES)==12
    plan={**profile,'status':'DRAFT','metadata_contract_sha256':'a'*64,
        'input_sha256':dict.fromkeys(w.INPUTS,'b'*64),'phase_files':list(w.PHASE_FILES),'approval_sha256':{}}
    w.require_plan(plan,frozen=False)


def test_append_reserves_inventory_without_rehashing_growing_prefix(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'PRIVATE',tmp_path/'private');writer=w.Journal()
    monkeypatch.setattr(w,'digest',lambda path:pytest.fail('Repeated growing-prefix hash'))
    try:
        writer.append({'row':1,'values':['P','G','A','x','B','y']})
        before=(w.PRIVATE/w.DATA_FILE).stat().st_size
        with pytest.raises(w.FitError,match='JOURNAL_RESERVE'):
            writer.append({'row':2,'values':['x'*2097152]})
        assert (w.PRIVATE/w.DATA_FILE).stat().st_size==before
    finally:writer.close()


def test_partial_inventory_prefix_failure_refreshes_actual_two_file_snapshot(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'PRIVATE',tmp_path/'private');writer=w.Journal()
    writer.append({'row':1,'values':['P','G','A','x','B','y']})
    def partial(*args):
        writer.close();path=w.PRIVATE/'inventory.json';path.write_bytes(b'{"partial"');path.chmod(0o600)
        raise OSError('manufactured partial inventory')
    monkeypatch.setattr(writer,'finish',partial)
    state={**progress(),'passed':True,'failure':None}
    w.finish_journal(writer,{'input_sha256':{}},'a'*64,'b'*64,state)
    assert state['passed'] is False and state['inventory_finalized'] is False
    assert set(state['private_journal']['files'])=={w.DATA_FILE,'inventory.json'}
    assert state['private_journal']['files']['inventory.json']['bytes']==10


def test_late_floor_failure_keeps_complete_journal_and_false_public_receipt(tmp_path,monkeypatch):
    (tmp_path/'results').mkdir();monkeypatch.setattr(w,'ROOT',tmp_path);monkeypatch.setattr(w,'PRIVATE',tmp_path/'private')
    plan={'input_sha256':{},'approval_sha256':{},'metadata_contract_sha256':'a'*64}
    protocol=tmp_path/'protocol.json';protocol.write_bytes(w.encoded(plan))
    for name in ('require_plan','authenticate','verify_approvals'):monkeypatch.setattr(w,name,lambda *a,**k:None)
    monkeypatch.setattr(w.os,'sched_setaffinity',lambda *a:None,raising=False)
    monkeypatch.setattr(w.resource,'setrlimit',lambda *a:None)
    monkeypatch.setattr(w,'contract_digest',lambda value:'a'*64)
    original_snapshot=w.snapshot
    monkeypatch.setattr(w,'snapshot',lambda path,*a,**k:original_snapshot(path,*a,**k) if path==w.PRIVATE
        else {'files':{},'logical_bytes':0,'allocated_bytes':0})
    caches={name:{'path':str(tmp_path/name),'maximum_bytes':1,'files':{}}
        for name in ('source_cache','B2_cache','B3_cache')}
    monkeypatch.setattr(w,'contracts',lambda:{**caches,'expected_rows':1})
    def inspect(metadata,journal,state):
        journal.append({'row':1,'values':['P','G','A','literal','B','']});journal.close()
        state.update(rows_written=1,rows_matched=1,comparison_completed=True,census_completed=True,
            turn_census=w.turn_census(w.PRIVATE/w.DATA_FILE),public_census_exported=True)
    monkeypatch.setattr(w,'inspect',inspect)
    calls=[]
    def guard(plan,extra=0,prelaunch=False):
        if extra:calls.append(extra);raise w.FitError('RESOURCE_LIMIT')
    monkeypatch.setattr(w,'resources',guard)
    assert w.run(protocol,w.digest(protocol))==1 and len(calls)==1
    public=json.loads((tmp_path/w.RESULT).read_bytes());private=json.loads((w.PRIVATE/'inventory.json').read_bytes())
    assert public['passed'] is False and public['final_check_failure']['code']=='RESOURCE_LIMIT'
    assert private['failure'] is public['run_failure'] is None and public['inventory_finalized'] is True
    assert public['all10_source_B2_B3_files_unchanged_before_after'] is True


def test_near_cap_candidate_plus_late_failure_still_exports_no_label_subset(tmp_path):
    path=tmp_path/'rows';write_labels(path,['A'*256],['B'*256])
    report={'schema':'synthetic','passed':True,'failure':None,'turn_census':w.turn_census(path),
        'public_census_exported':True,'padding':''}
    report['padding']='x'*(8190-len(w.encoded(report)))
    assert len(w.encoded(report))==8190
    calls=[]
    def late_guard(pending):calls.append(pending);raise w.FitError('RESOURCE_LIMIT')
    public=w.finish_public(report,late_guard)
    assert calls==[8190] and len(w.encoded(public))<=8192
    assert public['passed'] is False and public['failure']['code']=='RESULT_CAP'
    assert public['final_check_failure']['code']=='RESOURCE_LIMIT'
    assert public['candidate_bytes']>8192 and public['public_census_exported'] is False
    assert all(item['census'] is None and item['census_exported'] is False for item in public['turn_census'].values())
