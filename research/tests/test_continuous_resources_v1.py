"""Synthetic journal/identity/rounding contracts; no accepted inputs activated."""
import hashlib
import importlib.util
import json
from pathlib import Path
from fractions import Fraction as F

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('continuous_resource_fixture',ROOT/'scripts/audit_continuous_resources_v1.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


def test_import_and_profile_never_activate_contracts_or_arrays(monkeypatch):
    def forbidden(*a,**k):raise AssertionError('No actual activation')
    monkeypatch.setattr(w,'contracts',forbidden);monkeypatch.setattr(w.np,'load',forbidden)
    p={**w.profile_contract(),'status':'DRAFT','metadata_contract_sha256':'a'*64,
        'input_sha256':dict.fromkeys(w.INPUTS,'b'*64),'phase_files':list(w.PHASE_FILES),'approval_sha256':{}}
    w.require_plan(p,frozen=False)
    with pytest.raises(ValueError):w.require_plan(p)
    p['phase_files'].pop()
    with pytest.raises(ValueError):w.require_plan(p,frozen=False)


def test_accepted_closure_dict_and_list_formats_are_explicit():
    sha='a'*64
    expected=[('results/retained.json',17,sha)]
    assert w.closure_entries({'results/retained.json':{'bytes':17,'sha256':sha}})==expected
    assert w.closure_entries([['results/retained.json',17,sha]])==expected
    for malformed in (None,{},[['x',17]],{'x':{'bytes':17}},[['x',True,sha]],[['x',17,'bad']]):
        with pytest.raises(ValueError):w.closure_entries(malformed)


def test_fixed_peak_routes_and_single_baseline_cover163_vertices_per_context():
    for context in w.CONTEXTS:
        pack=w.context_spec(context)
        assert pack['baseline']=={'journal':'V2','file':f'endpoints/{context}_0_zero.npy'}
        assert len(pack['peaks'])==162 and len({(x['journal'],x['file'])for x in pack['peaks']})==162
        assert all(x['journal']=='V4'for x in pack['peaks'][80:])
        if context==w.CONTEXTS[0]:assert all(x['journal']=='V2'for x in pack['peaks'][:80])
        else:
            assert all(x['journal']=='V2'for x in pack['peaks'][:58])
            assert all(x['journal']=='V3'for x in pack['peaks'][58:80])
        assert all(x['file'].endswith('_peak.npy')for x in pack['peaks'])


def bound_fixture():
    rows=[];events=[]
    for i in range(81):
        rows.append([i+1,f'G{i}','literal_zero_factor',[],str(F(1,3)),str(F(1,7)),str(F(2,5)),str(F(i,10**40)),str(F(i+1,10**42))])
        events.extend([f'G{i}_RNA',f'G{i}_protein'])
    return {'columns':['index','gene','family','parameter_indices','A','B','M','TC','TL'],'rows':rows,
        'event_order':events,'outward_upper_mol_s':[1e99]*162}


def test_exact_requests_ignore_prior_float_vector_and_add_no_RNA_length_factor():
    b=bound_fixture();q=w.exact_requests(b,b['event_order'])
    assert len(q)==162 and all(type(x)is F for x in q)
    assert q[0]==0 and q[1]==F(1,10**42)*36_000_000_000_000_000
    assert q[2]==F(1,10**40)*36_000_000_000_000_000
    assert b['outward_upper_mol_s']==[1e99]*162
    for mutation in ['order','negative','float','noncanonical']:
        altered=json.loads(json.dumps(b))
        if mutation=='order':altered['event_order'][0]='wrong'
        elif mutation=='negative':altered['rows'][0][-1]='-1/100'
        elif mutation=='float':altered['rows'][0][-1]=0.1
        else:altered['rows'][0][-1]='2/4'
        with pytest.raises(ValueError):w.exact_requests(altered,b['event_order'])


def test_ID_lift_is_bit_preserving_zero_padding_and_rejects_wrong_maps():
    old={'reaction_ids':['a','b'],'metabolite_ids':['x'],'shape':[1,2]}
    new={'reaction_ids':['new','b','a'],'metabolite_ids':['extra','x'],'shape':[2,3],
        'embedding':{'old_shape':[1,2],'new_shape':[2,3],'row_indices':[1],'column_indices':[2,1],'new_column_indices':[0]}}
    index=w.embedding_columns(old,new)
    v=np.array([-0.,2.],dtype='<f8');answer=w.lift(v,index,3)
    assert answer[[2,1]].tobytes()==v.tobytes()and answer[0].tobytes()==np.float64(0).tobytes()
    new['embedding']['column_indices']=[1,2]
    with pytest.raises(ValueError):w.embedding_columns(old,new)


def test_journal_auth_includes_opaque_files_and_derived_directories(tmp_path):
    prefix=tmp_path/'old';(prefix/'nested').mkdir(parents=True,mode=0o700);prefix.chmod(0o700)
    expected={}
    for name in ['nested/not_interpreted.npy','metadata.json']:
        p=prefix/name;p.write_bytes(b'opaque');p.chmod(0o600);s=p.stat()
        expected[name]={'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'sha256':w.digest(p)}
    assert w.authenticate_journal(prefix,expected)==expected
    (prefix/'nested/not_interpreted.npy').write_bytes(b'changed')
    with pytest.raises(ValueError):w.authenticate_journal(prefix,expected)
    (prefix/'nested/not_interpreted.npy').write_bytes(b'opaque');(prefix/'extra').mkdir()
    with pytest.raises(ValueError):w.authenticate_journal(prefix,expected)


def test_operator_reader_does_not_coalesce_duplicate_or_unsorted_storage(tmp_path):
    from scipy.sparse import csr_matrix
    S=csr_matrix(np.array([[-1.,1.],[0.,0.]],dtype='<f8'));bounds=np.array([[0.,2.],[0.,2.]],dtype='<f8')
    meta={'shape':[2,2],'reaction_ids':['a','b'],'metabolite_ids':['x','y'],'audits':[]}
    meta['hashes']=w.operator_hashes(S,bounds,meta)
    paths={'matrix':str(tmp_path/'S.npz'),'bounds':str(tmp_path/'B.npy'),'metadata':str(tmp_path/'meta.json')}
    def save(indices):
        np.savez(paths['matrix'],data=S.data.astype('<f8'),indices=np.asarray(indices,dtype='<u4'),indptr=S.indptr.astype('<u4'),shape=np.array(S.shape,dtype='<i8'))
    save([0,1]);np.save(paths['bounds'],bounds);Path(paths['metadata']).write_text(json.dumps(meta))
    loaded=w.read_operator_files(paths)
    assert loaded['matrix'].shape==(2,2)
    for indices in ([0,0],[1,0]):
        save(indices)
        with pytest.raises(ValueError):w.read_operator_files(paths)


def test_capacities_source_shape_and_owner_order_remain_literal():
    summary={'contexts':{'fixture':{'capacities':[0.5,2.]}}}
    assert w.read_capacities(summary,'fixture',2).tobytes()==np.array([.5,2.],dtype='<f8').tobytes()
    for values in ([0.,2.],[float('nan'),2.],[True,2.],[1.]):
        summary['contexts']['fixture']['capacities']=values
        with pytest.raises(ValueError):w.read_capacities(summary,'fixture',2)


def test_gate_failure_is_retained_for_both_contexts_and_is_not_infeasibility(monkeypatch):
    calls=[]
    def fake(*args,**kw):calls.append(1);return {'schema':'convex_envelope_v1','passed':False,'rho':'2','gates':{'simplex':False}}
    packs={c:{'matrix':None,'bounds':None,'baseline':None,'peaks':None,'capacities':None,'tasks':None,'ports':None}for c in w.CONTEXTS}
    result=w.assess_contexts(packs,tuple(F(0)for _ in range(162)),fake)
    assert len(calls)==2 and result['passed']is False and result['infeasibility_proved']is False
    assert set(result['contexts'])==set(w.CONTEXTS)


def test_whole_journal_after_auth_runs_even_if_loading_fails(monkeypatch):
    m={'journals':{'x':{'path':'fixture','files':{}}}};calls=[]
    monkeypatch.setattr(w,'contracts',lambda:m)
    monkeypatch.setattr(w,'authenticate_journals',lambda meta:calls.append(1)or{})
    monkeypatch.setattr(w,'read_saved_inputs',lambda meta:(_ for _ in ()).throw(ValueError('failed numeric read')))
    with pytest.raises(ValueError,match='failed numeric read'):w.intake({'metadata_contract_sha256':w.contract_digest(m)})
    assert len(calls)==2


def test_final_floor_failure_still_writes_exclusive_failed_receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'ROOT',tmp_path);(tmp_path/'results').mkdir()
    p={**w.profile_contract(),'status':'FROZEN','metadata_contract_sha256':'a'*64,'phase_files':list(w.PHASE_FILES),
        'input_sha256':{},'approval_sha256':{}}
    monkeypatch.setattr(w,'read',lambda *a:p);monkeypatch.setattr(w,'require_plan',lambda *a,**k:None)
    monkeypatch.setattr(w,'authenticate',lambda *a:None);monkeypatch.setattr(w,'digest',lambda *a:'a'*64)
    monkeypatch.setattr(w,'intake',lambda *a:{'passed':True});monkeypatch.setattr(w.os,'sched_setaffinity',lambda *a:None,raising=False)
    monkeypatch.setattr(w.resource,'setrlimit',lambda *a:None);calls=[]
    def resources(*a,**k):
        calls.append(1)
        if len(calls)>1:raise ValueError('late floor')
        return {}
    monkeypatch.setattr(w,'resources',resources)
    assert w.run('fixture','a'*64)==1 and len(calls)==2
    result=json.loads((tmp_path/w.RESULT).read_text());assert result['passed']is False and result['failure']['message']=='late floor'
    with pytest.raises(FileExistsError):w.run('fixture','a'*64)
