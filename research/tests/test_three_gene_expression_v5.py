"""New domain scope, without clipping or any cell/model/solver call."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('expression_v5',Path(__file__).parents[1]/'scripts/run_three_gene_expression_v5.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def test_exact_biological_input_identity_excludes_history_paths():
    assert worker.STRICT_INPUTS==('m_PTEN','m_DUSP6','m_SPRY2','ag_PTEN','ag_DUSP6','ag_SPRY2',
                                 'ig_SPRY2','EIF4E','ppERKnuc','pRSKnuc')
    assert not any('/' in name for name in worker.STRICT_INPUTS)


def fixture():
    names=[*worker.RETAINED_STATES,'unretained_native']
    return np.ones((2,len(names))),names


def test_tiny_signed_complex_is_retained_and_reported():
    values,names=fixture();index=names.index('Sp_E1HE4');values[0,index]=-2.67e-28
    original=values.copy();report=worker.domain_diagnostics(values,names)
    assert report['SPRY2_negative_component_cells']==1
    assert report['SPRY2_component_minimum_nM']==-2.67e-28
    assert report['SPRY2_aggregate_minimum_nM']>0
    assert np.array_equal(values,original)


@pytest.mark.parametrize('name',worker.STRICT_INPUTS)
def test_actual_birth_domain_inputs_remain_strict(name):
    values,names=fixture();values[0,names.index(name)]=-1e-28
    with pytest.raises(ValueError,match='input'):worker.domain_diagnostics(values,names)


def test_negative_aggregate_or_native_floor_violation_still_reject():
    values,names=fixture()
    for name in worker.SPRY2_FORMS:values[:,names.index(name)]=0
    values[0,names.index('Sp_E1HE4')]=-1e-28
    with pytest.raises(ValueError,match='aggregate'):worker.domain_diagnostics(values,names)
    values,names=fixture();values[0,-1]=-1e-10
    assert worker.domain_diagnostics(values,names)['minimum_native_nM']==-1e-10
    values[0,-1]=-1e-8
    with pytest.raises(ValueError,match='floor'):worker.domain_diagnostics(values,names)


def test_nonfinite_and_duplicate_identities_reject():
    values,names=fixture();values[0,0]=np.nan
    with pytest.raises(ValueError):worker.domain_diagnostics(values,names)
    values,names=fixture();names[-1]=names[0]
    with pytest.raises(ValueError):worker.domain_diagnostics(values,names)


def test_exact_frozen_v2_domain_contract_is_registered():
    plan={'schema':'three_gene_expression_v5','status':'FROZEN','run_directory':'runs/three_gene_expression_v5',
        'source':worker.SOURCE,'times':list(worker.TIMES),'events':worker.event_records(),
        'conditions':worker.conditions(),'retained_states':list(worker.RETAINED_STATES),'raw_bytes':30708,
        'maximum_code_bytes':163840,'maximum_raw_bytes':32768,'full_state_journal':worker.journal_contract(),
        'criteria':{'strict_source_inputs':list(worker.STRICT_INPUTS),'SPRY2_aggregate_minimum_nM':0.},
        'numerics':{'m_SPRY2_native_atol_nM':1e-18,'other_native_atol_nM':1e-12},
        'input_sha256':{name:'a'*64 for name in worker.INPUTS}}
    worker.require_plan(plan)
    plan['criteria']['strict_source_inputs']=list(worker.STRICT_INPUTS[:-1])
    with pytest.raises(ValueError):worker.require_plan(plan)
    plan['criteria']['strict_source_inputs']=list(worker.STRICT_INPUTS);plan['status']='DRAFT'
    with pytest.raises(ValueError):worker.require_plan(plan)


def test_completed_case_collects_scipy_cycle_without_changing_numeric_trace():
    # SciPy's callable wrappers close over the solver itself and the supplied
    # observer. The new boundary releases only engines, keeping saved numbers.
    import gc
    import weakref
    from scipy.integrate._ivp.base import OdeSolver

    class SyntheticObserver:
        def __call__(self,time,state):
            return -np.asarray(state)

    previously_enabled=gc.isenabled();gc.disable()
    try:
        observer=SyntheticObserver()
        solver=OdeSolver(observer,0.,np.array([1.]),1.,False)
        observer_ref=weakref.ref(observer);solver_ref=weakref.ref(solver)
        retained=np.array([[1.],[.5]]);expected=retained.copy()
        del solver
        assert solver_ref() is not None and observer_ref() is observer
        del observer
        assert solver_ref() is not None and observer_ref() is not None
        gc.collect()
        assert solver_ref() is None and observer_ref() is None
        assert np.array_equal(retained,expected)
    finally:
        if previously_enabled:gc.enable()
        gc.collect()


def test_worker_collection_boundary_follows_assessment_and_numeric_capture():
    import ast
    tree=ast.parse(Path(worker.__file__).read_text())
    run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    loop=next(n for n in ast.walk(run) if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple)
              and [n.id for n in n.target.elts]==['index','case'])
    assert ast.unparse(loop.body[-3].value).startswith('assess(trace, observer, model, plan, case)')
    assert isinstance(loop.body[-2],ast.Delete) and [n.id for n in loop.body[-2].targets]==['observer']
    assert ast.unparse(loop.body[-1])=='gc.collect()'
    assert any(isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=="traces[case['name']]" for n in loop.body[:-3])


def test_only_transcription_off_relative_tolerances_change():
    assert [c['rtol'] for c in worker.conditions()]==[1e-7,1e-9,1e-7,1e-9,1e-9,1e-11]


def test_failed_assessment_keeps_exact_errors_and_pool_report():
    errors={'RNA_decay':1.6754924051153621,'other':.2}
    pool={'passed':True,'maximum_normalized_violation':0.}
    with pytest.raises(worker.SourceAssessmentError) as caught:
        worker.require_assessment(errors,pool)
    assert caught.value.assessment=={'maximum_normalized_errors':errors,'SPRY2_pool':pool}
    worker.require_assessment({'RNA_decay':.9},pool)
    with pytest.raises(worker.SourceAssessmentError):
        worker.require_assessment({'RNA_decay':.9},{'passed':False})


def synthetic_trace():
    return {'species':['synthetic_'+str(i) for i in range(1202)],'times':np.asarray(worker.TIMES),
            'native_concentrations':np.arange(12020,dtype=np.float64).reshape(10,1202)}


def test_full_state_journal_retains_all_values_and_fits_bound(tmp_path):
    prefix=tmp_path/'journal';prefix.mkdir(mode=0o700)
    trace=synthetic_trace();original=trace['native_concentrations'].copy()
    for name in worker.CONDITION_NAMES:
        inventory=worker.save_full_state(prefix,name,trace)
        assert inventory[name+'.npy']['bytes']==96288
        assert np.array_equal(np.load(prefix/(name+'.npy'),allow_pickle=False),original)
    assert np.array_equal(original,trace['native_concentrations'])
    assert set(inventory)=={*(n+'.npy' for n in worker.CONDITION_NAMES),'species.json'}
    assert sum(row['bytes'] for row in inventory.values())<=6*96288+65536<1048576
    assert all((prefix/n).stat().st_mode&0o777==0o600 for n in inventory)


def test_journal_rejects_changed_shape_dtype_order_and_reuse(tmp_path):
    prefix=tmp_path/'journal';prefix.mkdir(mode=0o700);trace=synthetic_trace()
    worker.save_full_state(prefix,worker.CONDITION_NAMES[0],trace)
    with pytest.raises((ValueError,FileExistsError)):
        worker.save_full_state(prefix,worker.CONDITION_NAMES[0],trace)
    trace['species'].reverse()
    with pytest.raises(ValueError,match='order'):
        worker.save_full_state(prefix,worker.CONDITION_NAMES[1],trace)
    trace=synthetic_trace();trace['native_concentrations']=np.ones((10,1201))
    with pytest.raises(ValueError):worker.save_full_state(prefix,worker.CONDITION_NAMES[1],trace)
    trace=synthetic_trace();trace['native_concentrations']=trace['native_concentrations'].astype(np.float32)
    with pytest.raises(ValueError):worker.save_full_state(prefix,worker.CONDITION_NAMES[1],trace)
    with pytest.raises(ValueError):worker.save_full_state(prefix,'../escape',synthetic_trace())


def test_journal_rejects_extra_file_or_symlink(tmp_path):
    prefix=tmp_path/'journal';prefix.mkdir(mode=0o700)
    (prefix/'unknown').write_bytes(b'x')
    with pytest.raises(ValueError):worker.journal_inventory(prefix)
    (prefix/'unknown').unlink();(prefix/'species.json').symlink_to(tmp_path/'missing')
    with pytest.raises(ValueError):worker.journal_inventory(prefix)


def test_full_state_write_precedes_assessment():
    import ast
    tree=ast.parse(Path(worker.__file__).read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    loop=next(n for n in ast.walk(run) if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple)
              and [n.id for n in n.target.elts]==['index','case'])
    calls=[n for statement in loop.body for n in ast.walk(statement) if isinstance(n,ast.Call)]
    journal=next(i for i,n in enumerate(calls) if isinstance(n.func,ast.Name) and n.func.id=='save_full_state')
    assessment=next(i for i,n in enumerate(calls) if isinstance(n.func,ast.Name) and n.func.id=='assess')
    assert journal<assessment


def test_returned_nonfinite_values_are_journaled_before_assessment(tmp_path):
    prefix=tmp_path/'journal';prefix.mkdir(mode=0o700);trace=synthetic_trace()
    trace['native_concentrations'][0,0]=np.nan
    worker.save_full_state(prefix,worker.CONDITION_NAMES[0],trace)
    saved=np.load(prefix/(worker.CONDITION_NAMES[0]+'.npy'),allow_pickle=False)
    assert np.array_equal(saved,trace['native_concentrations'],equal_nan=True)


def test_new_phase_accounts_for_its_own_versioned_docs_and_reviews():
    import ast
    tree=ast.parse((Path(worker.__file__).parent/'launch_three_gene_expression_v5.py').read_text())
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='CODE_FILES' for t in n.targets)))
    assert len(names)==23 and len(set(names))==23
    assert all('v5' in name.lower() for name in names)
    assert 'docs/THREE_GENE_EXPRESSION_V5.md' in names
    assert 'docs/THREE_GENE_EXPRESSION_V5_RESULT.md' in names
