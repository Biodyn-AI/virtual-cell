"""Protocol/retention guards for the prospective six-integration worker."""
import copy
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SPEC=importlib.util.spec_from_file_location('three_gene_run',Path(__file__).parents[1]/'scripts/run_three_gene_expression.py')
runner=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(runner)


def fixture():
    return {'schema':'three_gene_expression_v1','status':'FROZEN','run_directory':'runs/three_gene_expression_v1',
            'times':list(runner.TIMES),'events':runner.event_records(),'retained_states':list(runner.RETAINED_STATES),
            'conditions':runner.conditions(),'raw_bytes':30708,'maximum_code_bytes':163840,'maximum_raw_bytes':32768,
            'numerics':{'m_SPRY2_native_atol_nM':1e-18,'other_native_atol_nM':1e-12},
            'input_sha256':{name:'a'*64 for name in runner.INPUTS},'source':'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'}


def test_exact_frozen_owner_grid_cases_and_inputs_required():
    plan=fixture();runner.require_plan(plan)
    for key,value in [('schema','old_schema'),('status','DRAFT'),('run_directory','runs/other'),('raw_bytes',32769)]:
        bad=copy.deepcopy(plan);bad[key]=value
        with pytest.raises(ValueError):runner.require_plan(bad)
    for key in ['events','conditions','times','retained_states']:
        bad=copy.deepcopy(plan);bad[key]=bad[key][:-1]
        with pytest.raises(ValueError):runner.require_plan(bad)
    bad=copy.deepcopy(plan);bad['input_sha256'].pop(next(iter(bad['input_sha256'])))
    with pytest.raises(ValueError):runner.require_plan(bad)


def test_subsequence_reference_comparison_is_identity_bound():
    times=np.asarray(runner.TIMES);full=np.arange(241)*360.
    assert np.array_equal(full[runner.reference_indices(full,times)],times)
    with pytest.raises(ValueError):runner.reference_indices(full,np.r_[times[:-1],86401])
    with pytest.raises(ValueError):runner.reference_indices(full[::-1],times)


def test_raw_capture_reorders_by_name_and_keeps_counter_failure_values():
    names=[*runner.RETAINED_STATES[::-1],*['counter'+str(i) for i in range(6)]]
    matrix=np.arange(10*49,dtype=float).reshape(10,49)
    trace={'species':names,'times':np.asarray(runner.TIMES),'events':runner.EVENTS,
           'native_concentrations':matrix,'cumulative_birth_mol':np.full((10,6),np.nan),
           'birth_rate_mol_s':np.zeros((10,6))}
    record=runner.capture(trace)
    assert np.array_equal(record['states'][:,0],matrix[:,42])
    assert np.isnan(record['births']).all()
