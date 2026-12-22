"""New domain scope, without clipping or any cell/model/solver call."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('expression_v4',Path(__file__).parents[1]/'scripts/run_three_gene_expression_v4.py')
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
    plan={'schema':'three_gene_expression_v4','status':'FROZEN','run_directory':'runs/three_gene_expression_v4',
        'source':worker.SOURCE,'times':list(worker.TIMES),'events':worker.event_records(),
        'conditions':worker.conditions(),'retained_states':list(worker.RETAINED_STATES),'raw_bytes':30708,
        'maximum_code_bytes':131072,'maximum_raw_bytes':32768,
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
