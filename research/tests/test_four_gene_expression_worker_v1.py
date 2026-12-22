"""Projection, evidence preservation and failure tests without a cell engine."""
import ast
import copy
import importlib.util
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('four_gene_worker',Path(__file__).parents[1]/'scripts/run_four_gene_expression_v1.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def trace():
    species=[f'native_{i}' for i in range(1196)]+['cumulative_'+e.name+'_birth_reference' for e in worker.EVENTS]
    values=np.arange(12040,dtype=np.float64).reshape(10,1204)
    return {'species':species,'events':worker.EVENTS,'times':np.array(worker.TIMES),
        'native_concentrations':values,'cumulative_birth_mol':values[:,-8:].copy()*1e-21,
        'birth_rate_mol_s':np.arange(80,dtype=float).reshape(10,8)*1e-25,
        'volume_litre':1e-12,'nfev':17,'njev':3,'nlu':2,
        'SPRY2_native_absolute_tolerance_nM':1e-18}


def test_every_legacy_field_projects_without_aliasing_or_mutation():
    original=trace();before=copy.deepcopy(original);old=worker.legacy_projection(original)
    assert old['events']==worker.accepted_v5.EVENTS and old['species']==original['species'][:1202]
    assert old['native_concentrations'].shape==(10,1202)
    for key,count in [('native_concentrations',1202),('cumulative_birth_mol',6),('birth_rate_mol_s',6)]:
        assert np.array_equal(old[key],original[key][:,:count])
        assert not np.shares_memory(old[key],original[key])
        assert np.array_equal(before[key],original[key])
    for key in ['times','volume_litre','nfev','njev','nlu','SPRY2_native_absolute_tolerance_nM']:
        assert np.array_equal(old[key],original[key])
    original['species'][-1]='wrong'
    with pytest.raises(ValueError):worker.legacy_projection(original)


def test_legacy_assessment_receives_exact_pinned_parent_semantics(monkeypatch):
    parent={'sentinel':object()};observer=object();model=object();case=object()
    assessment=Mock(return_value={'passed':True});monkeypatch.setattr(worker.accepted_v5,'assess',assessment)
    assert worker.legacy_assessment(trace(),observer,model,parent,case)=={'passed':True}
    args=assessment.call_args.args
    assert args[1:] == (observer,model,parent,case) and args[3] is parent
    assert args[0]['events']==worker.accepted_v5.EVENTS


def test_comparison_checks_all_native_and_old_counter_values():
    current=trace();current['cumulative_birth_mol']=current['native_concentrations'][:,-8:]*current['volume_litre']*1e-9
    old=current['native_concentrations'][:,:1202].copy()
    metadata={'species':current['species'][:1202],'times':list(worker.TIMES),'shape':[10,1202]}
    result=worker.compare_parent(current,old,metadata)
    assert result=={'all1196_states':0.,'old_six_counters':0.}
    old[4,900]+=1000
    with pytest.raises(ValueError,match='comparison'):worker.compare_parent(current,old,metadata)
    old=current['native_concentrations'][:,:1202].copy();old[-1,-1]+=10
    with pytest.raises(ValueError,match='comparison'):worker.compare_parent(current,old,metadata)


@pytest.mark.parametrize('kind',['normal','nonfinite','wrong_shape','wrong_dtype'])
def test_journal_saves_returned_numeric_values_before_exact_assessment(tmp_path,kind):
    prefix=tmp_path/'journal';prefix.mkdir(mode=0o700);returned=trace()
    if kind=='nonfinite':returned['native_concentrations'][0,0]=np.nan
    if kind=='wrong_shape':returned['native_concentrations']=returned['native_concentrations'][:,:-1]
    if kind=='wrong_dtype':returned['native_concentrations']=returned['native_concentrations'].astype(np.float32)
    inventory=worker.save_full_state(prefix,worker.CONDITION_NAMES[0],returned,'a'*64)
    saved=np.load(prefix/(worker.CONDITION_NAMES[0]+'.npy'),allow_pickle=False)
    assert saved.dtype==returned['native_concentrations'].dtype
    assert np.array_equal(saved,returned['native_concentrations'],equal_nan=True)
    assert set(inventory)=={worker.CONDITION_NAMES[0]+'.npy','species.json'}
    if kind!='normal':
        with pytest.raises(ValueError):worker.check_trace(returned)
    else:worker.check_trace(returned)
    with pytest.raises(FileExistsError):worker.save_full_state(prefix,worker.CONDITION_NAMES[0],returned,'a'*64)


def test_six_arrays_fit_hard_private_budget_and_extra_entries_reject(tmp_path):
    prefix=tmp_path/'journal';prefix.mkdir(mode=0o700)
    for name in worker.CONDITION_NAMES:inventory=worker.save_full_state(prefix,name,trace(),'a'*64)
    assert sum(r['bytes'] for r in inventory.values())<1048576
    assert all((prefix/n).stat().st_mode&0o777==0o600 for n in inventory)
    (prefix/'extra').write_bytes(b'x')
    with pytest.raises(ValueError):worker.journal_inventory(prefix)


def test_frozen_plan_requires_exact_contract_and_complete_dependencies():
    plan={**worker.profile_contract(),'status':'FROZEN','input_sha256':{n:'a'*64 for n in worker.INPUTS},
        'PIK3C2A_source':{},'limits':{'CPU_seconds':900}}
    worker.require_plan(plan)
    plan['events']=plan['events'][:-1]
    with pytest.raises(ValueError):worker.require_plan(plan)
    plan={**worker.profile_contract(),'status':'DRAFT','input_sha256':{n:'a'*64 for n in worker.INPUTS}}
    with pytest.raises(ValueError):worker.require_plan(plan)


def test_raw_save_precedes_every_assessment_and_engine_cycle_release():
    tree=ast.parse(Path(worker.__file__).read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    loop=next(n for n in ast.walk(run) if isinstance(n,ast.For) and ast.unparse(n.target)=='case')
    text=[ast.unparse(n) for n in loop.body]
    assert next(i for i,t in enumerate(text) if 'save_full_state(' in t)<next(i for i,t in enumerate(text) if 'assess(' in t)
    assert text[-2:]==['del observer','gc.collect()']
    assert not any('raw.npz' in t.value for t in ast.walk(tree) if isinstance(t,ast.Constant) and isinstance(t.value,str))


def test_failure_json_retains_nonfinite_diagnostics_safely():
    payload=worker.safe_json({'x':np.inf,'y':[np.nan,np.float64(.25)]})
    assert payload=={'x':'inf','y':['nan',.25]}


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_direct_rhs_balance_cannot_be_hidden_by_max(bad):
    with pytest.raises(ValueError,match='balance'):worker.normalized_balance(bad,2e-25,1e-25)
    assert worker.normalized_balance(1e-25,2e-25,1e-25)==0


@pytest.mark.parametrize('name,limit',[('manifest.json',8192),('summary.json',24576)])
def test_registered_output_caps_reject_before_writing(tmp_path,monkeypatch,name,limit):
    monkeypatch.setattr(worker,'ROOT',tmp_path)
    plan={'phase_files':[name],'maximum_code_bytes':163840}
    path=tmp_path/name
    with pytest.raises(ValueError,match='JSON'):
        worker.write_json(path,{'padding':'x'*limit},plan)
    assert not path.exists()
    worker.write_json(path,{'padding':'x'*(limit-100)},plan)
    assert path.stat().st_size<=limit
