"""Manufactured integration controls only; no native context, private data or LP."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cyto162_fixture', ROOT/'scripts/run_cytoplasmic_resources_v4.py')
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


def test_profile_and_DRAFT_validation_are_lazy(monkeypatch):
    monkeypatch.setattr(worker, 'contracts', lambda: pytest.fail('real contracts activated'))
    profile = worker.profile_contract()
    plan = {**profile, 'status': 'DRAFT', 'metadata_contract_sha256': 'a'*64,
        'input_sha256': dict.fromkeys(worker.INPUTS, 'a'*64), 'approval_sha256': {},
        'phase_files': [worker.RUN_DIRECTORY+'/manifest.json', worker.RUN_DIRECTORY+'/summary.json']}
    worker.require_plan(plan, frozen=False)
    with pytest.raises(ValueError): worker.require_plan(plan)
    plan['status'] = 'FROZEN'; plan['approval_sha256'] = dict.fromkeys(worker.APPROVALS, 'b'*64)
    worker.require_plan(plan)
    plan['metadata_contract_sha256'] = 'bad'
    with pytest.raises(ValueError): worker.require_plan(plan)


def test_fixed_new_axes_and_two_operator_gates_precede_every_LP():
    batches = worker.batches()
    assert len(batches) == 22
    for context in worker.CONTEXTS:
        items = [b for b in batches if b['context'] == context]
        assert [b['offset'] for b in items] == list(range(80, 162, 8))
        assert [i for b in items for i in b['axes']] == list(range(80, 162))
    gates = {c: {'passed': True, 'protocol_sha256': 'a'*64, 'context': c,
        'all_pins_unchanged_after': True, 'embedding_passed': True, 'operator_metadata_sha256': 'b'*64} for c in worker.CONTEXTS}
    worker.require_operator_gates(gates, 'a'*64, dict.fromkeys(worker.CONTEXTS, 'b'*64))
    for mutation in ['missing', 'failed', 'hash', 'embedding']:
        altered = deepcopy(gates)
        if mutation == 'missing': altered.pop(worker.CONTEXTS[1])
        elif mutation == 'failed': altered[worker.CONTEXTS[1]]['passed'] = False
        elif mutation == 'hash': altered[worker.CONTEXTS[1]]['operator_metadata_sha256'] = '0'*64
        else: altered[worker.CONTEXTS[1]]['embedding_passed'] = False
        with pytest.raises(ValueError): worker.require_operator_gates(altered, 'a'*64, dict.fromkeys(worker.CONTEXTS, 'b'*64))
    for context, offset in [(worker.CONTEXTS[0], 0), (worker.CONTEXTS[1], 79), (worker.CONTEXTS[1], 161)]:
        with pytest.raises(ValueError): worker.validate_batch(context, offset)


def test_one_context_loader_calls_only_one_constructor_and_the_unchanged_medium(monkeypatch):
    calls = []; human = object(); regp = object()
    cobra = SimpleNamespace(io=SimpleNamespace(read_sbml_model=lambda p: calls.append(('human', p)) or human,
        mat=SimpleNamespace(from_mat_struct=lambda v, model_id: calls.append(('regp', v, model_id)) or regp)))
    scipy = SimpleNamespace(loadmat=lambda p, variable_names: calls.append(('mat', p, variable_names)) or {'GP_model_20perc_bounds': 'struct'})
    medium = SimpleNamespace(apply_hams_regression_medium=lambda m,p: calls.append(('medium',m,p)) or {'unresolved': []})
    monkeypatch.setattr(worker, 'context_tools', lambda: (cobra, scipy, medium))
    assert worker.load_context(worker.CONTEXTS[0]) is human
    assert [v[0] for v in calls] == ['human', 'medium']
    assert calls[1][1] is human and str(calls[1][2]).endswith('human2_tasks.txt')
    calls.clear(); assert worker.load_context(worker.CONTEXTS[1]) is regp
    assert [v[0] for v in calls] == ['mat', 'regp']
    assert calls[0][2] == ['GP_model_20perc_bounds'] and calls[1][2] == 'GP_model_20perc_bounds'
    medium.apply_hams_regression_medium = lambda *args: {'unresolved': ['fixture']}
    with pytest.raises(ValueError): worker.load_context(worker.CONTEXTS[0])


def test_162_projection_preserves_old80_and_every_unwaived_raw_domain():
    raw = np.full((6,10,278), 2., dtype='<f8'); zero = list(range(36)); raw[:,:,zero] = -1e-60
    flags = np.where(raw<0, 12, 0).astype(np.uint8); derived = raw.copy(); derived[:,:,zero] = 0.
    selected = list(range(162)); old = derived[:,:,:80].copy()
    projected, report = worker.project_demands(raw, derived, flags, selected, zero, worker.array_digest(old))
    assert projected.shape == (6,10,162) and report['old80_bits_unchanged'] is True
    np.testing.assert_array_equal(projected[:,:,:80].view(np.uint64), old.view(np.uint64))
    np.testing.assert_array_equal(flags, np.where(raw<0,12,0).astype(np.uint8))
    for mutation in ['arithmetic', 'nonfinite', 'outside_flag', 'outside_bit', 'unconditional_zero', 'old80']:
        r,d,f = raw.copy(),derived.copy(),flags.copy(); expected=worker.array_digest(old)
        if mutation=='arithmetic': f[0,0,0]|=1
        elif mutation=='nonfinite': r[0,0,0]=np.nan
        elif mutation=='outside_flag': f[0,0,100]=8
        elif mutation=='outside_bit': d[0,0,100]+=1
        elif mutation=='unconditional_zero': d[0,0,0]=-0.
        else: expected='0'*64
        with pytest.raises(ValueError): worker.project_demands(r,d,f,selected,zero,expected)


def test_saved_demands_file_hash_and_RAMbits_must_both_match(tmp_path):
    prefix=tmp_path/'fresh';worker.create_journal(prefix)
    demand=np.ones((6,10,162),dtype='<f8');worker.save_array(prefix,'demands/births_mol_s.npy',demand)
    file_sha=worker.digest(prefix/'demands'/'births_mol_s.npy')
    loaded=worker.load_demands(prefix,file_sha,demand)
    np.testing.assert_array_equal(loaded,demand)
    changed=demand.copy();changed[2,4,100]+=1e-30
    changed[2,4,100]=np.nextafter(changed[2,4,100],np.inf)
    with pytest.raises(ValueError):worker.load_demands(prefix,file_sha,changed)
    (prefix/'demands'/'births_mol_s.npy').write_bytes(b'tampered')
    with pytest.raises(ValueError):worker.load_demands(prefix,file_sha,demand)


def test_full_source_prefix_and_legacy_compact_cost_prefix_are_both_bound():
    full=[{'name':'event'+str(i),'reaction':'r'+str(i),'gene':'G'+str(i),'product':'p'+str(i),
        'extent_compartment':'Cytoplasm','product_compartment':'Cytoplasm'}for i in range(80)]
    compact=[{k:e[k]for k in ('name','reaction','product')}for e in full]
    checksum=worker.contract_digest(full)
    worker.validate_old_event_prefix(full,compact,checksum)
    mutated=deepcopy(full);mutated[0]['gene']='wrong'
    with pytest.raises(ValueError):worker.validate_old_event_prefix(mutated,compact,checksum)
    mutated=deepcopy(compact);mutated[0]['reaction']='wrong'
    with pytest.raises(ValueError):worker.validate_old_event_prefix(full,mutated,checksum)


def operator_fixture():
    old={'matrix':csr_matrix([[1.,-1.]]),'bounds':np.array([[0.,10.],[0.,10.]]),
        'metadata':{'reaction_ids':['in','old'],'metabolite_ids':['a'],'audits':[{'event':'old'}]*80}}
    new={'matrix':csr_matrix([[1.,-1.,-2.,0.],[0.,0.,1.,-1.]]),
        'bounds':np.array([[0.,10.]]*4),'metadata':{'reaction_ids':['in','old','new','port'],
            'metabolite_ids':['a','token'],'audits':deepcopy(old['metadata']['audits'])+[{'event':'new'}]*82}}
    return old,new


def test_embedding_uses_full_operator_and_old80audit_prefix_and_lifts_in_RAM():
    old,new=operator_fixture();embedding=worker.prove_embedding(old,new)
    original=np.array([-0.,2.]);lifted=embedding.lift(original)
    assert embedding.verify_lift(original,lifted) is True
    assert lifted[:2].tobytes()==original.tobytes() and lifted[2:].tobytes()==np.zeros(2).tobytes()
    for mutation in ['S','bounds','audit','new_lower']:
        bad=deepcopy(new)
        if mutation=='S':bad['matrix'].data[0]+=1
        elif mutation=='bounds':bad['bounds'][0,1]+=1
        elif mutation=='audit':bad['metadata']['audits'][0]['event']='wrong'
        else:bad['bounds'][2,0]=1
        with pytest.raises(ValueError):worker.prove_embedding(old,bad)


def test_all_new_vectors_saved_before_assessment_and_old_axes_cannot_be_written(tmp_path):
    prefix=tmp_path/'fresh';worker.create_journal(prefix)
    returned={'capacity':float('nan'),'certificate_status':'failed candidate','translation_reaction':'t','delivery_reaction':'d',
        '_zero_fluxes':np.array([0.,np.nan]),'_capacity_fluxes':np.array([np.inf,-1.])}
    worker.save_endpoint(prefix,worker.CONTEXTS[0],80,returned)
    for suffix,key in [('zero','_zero_fluxes'),('peak','_capacity_fluxes')]:
        np.testing.assert_array_equal(np.load(prefix/'endpoints'/f'{worker.CONTEXTS[0]}_80_{suffix}.npy',allow_pickle=False),returned[key])
    with pytest.raises(FileExistsError):worker.save_endpoint(prefix,worker.CONTEXTS[0],80,returned)
    with pytest.raises(ValueError):worker.save_endpoint(prefix,worker.CONTEXTS[0],79,returned)
    with pytest.raises(FileExistsError):worker.require_fresh_batch(prefix,worker.CONTEXTS[0],80)


def test_new162_request_and_witness_counts_are224_per_context(monkeypatch):
    seen=[]
    def witness(certificate,q,include_fluxes):
        seen.append(q.copy());return {'admitted':True,'sum_endpoint_weights':0.,'maximum_balance_residual':0.,
            'incremental_balance_per_event':[0.]*162,'endpoint_weights':[0.]*162}
    monkeypatch.setattr(worker,'joint_witness',witness)
    rates=np.zeros((6,10,162));rates[:,:,100]=2.
    converted=worker.requests(rates)
    assert converted.shape==rates.shape and converted[0,0,100]==2*3.6e16
    report=worker.admissions({},converted,converted.max(axis=(0,1)))
    assert report['passed'] is True and report['witnesses']==224 and len(seen)==224
    np.testing.assert_array_equal(seen[163],converted.max(axis=(0,1)))
    assert all(q.shape==(162,) for q in seen)


def test_live_probe_throttles_floors_without_hashes_or_project_walk(monkeypatch):
    calls=[];monkeypatch.setattr(worker,'cpu_seconds',lambda:1.);monkeypatch.setattr(worker,'own_RSS',lambda:100)
    monkeypatch.setattr(worker,'live_floors',lambda value:calls.append(value))
    clock=[1.];monkeypatch.setattr(worker.time,'monotonic',lambda:clock[0]);probe=worker.live_probe({})
    probe();probe();assert len(calls)==1
    clock[0]=2.1;probe();assert len(calls)==2
    monkeypatch.setattr(worker,'cpu_seconds',lambda:3001.)
    with pytest.raises(ValueError):probe()


def test_child_stored_intake_is_anchored_to_parent_manifest_SHA(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'ROOT',tmp_path);monkeypatch.setattr(worker,'RUN_DIRECTORY','run')
    monkeypatch.setattr(worker,'PRIVATE',tmp_path/'private');worker.create_journal(worker.PRIVATE)
    (tmp_path/'run').mkdir();contract={'manufactured':'no actual inputs'};metadata_sha=worker.contract_digest(contract)
    plan={'input_sha256':{'fixture':'b'*64},'metadata_contract_sha256':metadata_sha}
    manifest={'protocol_sha256':'a'*64,**plan,'arrays':{'births_mol_s.npy':{'sha256':'c'*64,'bytes':1}}}
    path=tmp_path/'run'/'manifest.json';path.write_bytes(worker.encoded(manifest));external_sha=worker.digest(path)
    provenance={**manifest,'contract':contract};record=worker.PRIVATE/'demands'/'provenance.json'
    record.write_bytes(worker.encoded(provenance));record.chmod(0o600)
    worker.stored_metadata(plan,'a'*64,external_sha)
    provenance['arrays']['births_mol_s.npy']['sha256']='d'*64;record.write_bytes(worker.encoded(provenance))
    with pytest.raises(ValueError):worker.stored_metadata(plan,'a'*64,external_sha)
    path.write_bytes(worker.encoded(provenance))
    with pytest.raises(ValueError):worker.stored_metadata(plan,'a'*64,external_sha)


def test_all328_manufactured_vectors_are_preserved_without_old_vector_copies(tmp_path):
    prefix=tmp_path/'fresh';worker.create_journal(prefix)
    endpoint={'capacity':1.,'certificate_status':'manufactured','translation_reaction':'t','delivery_reaction':'d',
        '_zero_fluxes':np.array([0.,-0.]),'_capacity_fluxes':np.array([1.,2.])}
    for context in worker.CONTEXTS:
        for index in range(80,162):worker.save_endpoint(prefix,context,index,endpoint)
    inventory=worker.journal_inventory(prefix)
    assert len(inventory)==492 and sum(name.endswith('.npy')for name in inventory)==328
    assert all(not name.startswith('operators/')for name in inventory)
    assert all(int(Path(name).stem.split('_')[-2]if name.endswith('.npy')else Path(name).stem.split('_')[-1])>=80 for name in inventory)


def test_second_operator_failure_stops_before_any_axis_command(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'ROOT',tmp_path);monkeypatch.setattr(worker,'PRIVATE',tmp_path/'private')
    monkeypatch.setattr(worker,'RUN_DIRECTORY','run')
    plan={'phase_files':['run/manifest.json','run/summary.json'],'project_output_caps':{'manifest.json':32768,'summary.json':262144},
        'maximum_code_bytes':1048576,'input_sha256':{},'approval_sha256':{},'metadata_contract_sha256':'b'*64}
    monkeypatch.setattr(worker,'read',lambda path:plan);monkeypatch.setattr(worker,'require_plan',lambda *args,**kw:None)
    monkeypatch.setattr(worker,'guard',lambda *args,**kw:{})
    selected={'derivation':{},'old_bindings':{},'metadata':{'references':[]}}
    monkeypatch.setattr(worker,'intake',lambda *args:selected);monkeypatch.setattr(worker,'save_demands',lambda *args:{})
    monkeypatch.setattr(worker,'load',lambda *args:object());monkeypatch.setattr(worker.os,'sched_setaffinity',lambda *args:None)
    monkeypatch.setattr(worker.resource,'setrlimit',lambda *args:None)
    calls=[]
    def supervise(watch,context,offset,*args):
        calls.append((context,offset))
        assert offset is None
        if context==worker.CONTEXTS[1]:raise ValueError('manufactured second operator failure')
    monkeypatch.setattr(worker,'supervise_child',supervise)
    assert worker.run('fixture','a'*64)==1
    assert calls==[(worker.CONTEXTS[0],None),(worker.CONTEXTS[1],None)]
    result=json.loads((tmp_path/'run'/'summary.json').read_text())
    assert result['passed']is False and result['completed_batches']==[]
