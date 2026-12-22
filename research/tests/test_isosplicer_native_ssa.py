"""Pure registration guards; never construct an original gene/source solver."""
import importlib.util
import builtins
from pathlib import Path
import pytest

SPEC=importlib.util.spec_from_file_location('native_ssa',Path(__file__).parents[1]/'scripts/reproduce_isosplicer_native_ssa.py')


@pytest.fixture
def runner():
    module=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(module);return module


def test_only_new_frozen_exact_single_trajectory_plan_is_accepted(runner):
    plan={'schema':'vhcell.isosplicer_native_ssa.v1','status':'FROZEN_ROOT_REVIEWED',
        'action':'one_source_SRSF6_hook_trajectory','native_gene_or_SSA_authorized':True,
        'controls':runner.CONTROLS,'limits':runner.LIMITS,'PYTHONHASHSEED':'0','hook_source_SHA256':runner.HOOK_SHA}
    runner.validate_plan(plan)
    for key,value in [('schema','construction_only'),('status','DRAFT'),('native_gene_or_SSA_authorized',False),
                      ('PYTHONHASHSEED','random'),('hook_source_SHA256','wrong')]:
        with pytest.raises(ValueError):runner.validate_plan(dict(plan,**{key:value}))
    for key,value in [('horizon',231),('maxSteps',4999999),('replicate',2),('seed',0),('cudaDevices',[1])]:
        changed=dict(plan,controls=dict(runner.CONTROLS,**{key:value}))
        with pytest.raises(ValueError):runner.validate_plan(changed)


def test_historical_mutable_test_closures_are_not_active_dependencies(runner):
    assert 'tests/test_lm_payload_stage.py' not in runner.INPUTS
    assert 'scripts/reproduce_isosplicer_native_construction.py' in runner.INPUTS
    assert 'src/vhcell/isosplicer_hook_observer.py' in runner.INPUTS
    assert runner.CONTROLS['horizon']==232 and runner.CONTROLS['maxSteps']==5000000


@pytest.mark.parametrize('worker',['engine_worker','reader_worker'])
def test_internal_draft_worker_entry_rejects_before_imports(runner,monkeypatch,tmp_path,worker):
    original=builtins.__import__
    def blocked(name,*args,**kwargs):
        if name.split('.')[0] in ['numpy','lm','h5py','pyLM','pandas']:
            raise AssertionError('Candidate package import attempted before DRAFT guard')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',blocked)
    with pytest.raises(ValueError):getattr(runner,worker)({'status':'DRAFT'},tmp_path)


def test_stored_initial_row_cannot_shift_while_model_and_callback_stay_correct(runner):
    initial=[1000,1000,3050000];observation={'begin_counts':initial,'end_counts':[1000,1000,3050001]}
    runner.require_count_endpoints(initial,[1000,1000,3050001],observation,initial)
    with pytest.raises(ValueError):runner.require_count_endpoints([1000,1000,3050001],[1000,1000,3050001],observation,initial)
    with pytest.raises(ValueError):runner.require_count_endpoints(initial,[1000,1000,3050000],observation,initial)
