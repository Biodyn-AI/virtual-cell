"""Representation-only V2 fixtures; no actual RoadRunner/model/target calls."""
import ast
import importlib.util
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('ram_predict_v2',ROOT/'scripts/predict_ram_erk_v2.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)


def fixture():
    names=[*p.LIGANDS,'bound','ppERKnuc'];y=np.ones(len(names));y[-2]=-1e-20
    raw=np.column_stack(([0.,360.],np.tile(y,(2,1))))
    return names,y,raw


def test_t0_interpolation_roundoff_accepted_raw_unchanged():
    names,y,raw=fixture();raw[0,7]=np.nextafter(y[6],0);before=raw.copy()
    a=p.assess_return(raw,[0.,360.],names,y,rtol=1e-7,atol=1e-12)
    assert a['passed'] and a['initial_consistency_maximum_normalized_error']<=1
    assert np.array_equal(raw,before)


def test_each_run_tolerance_controls_only_initial_consistency():
    names,y,raw=fixture();raw[0,1]+=1e-8
    assert p.assess_return(raw,[0.,360.],names,y,rtol=1e-7,atol=1e-12)['passed']
    with pytest.raises(ValueError):p.assess_return(raw,[0.,360.],names,y,rtol=1e-9,atol=1e-14)
    raw[1,0]=359
    with pytest.raises(ValueError):p.assess_return(raw,[0.,360.],names,y,rtol=1e-7,atol=1e-12)


def test_biochemical_floor_and_strict_observer_unchanged():
    names,y,raw=fixture();raw[1,-1]=-1e-20
    a=p.assess_return(raw,[0.,360.],names,y,rtol=1e-7,atol=1e-12)
    assert a['native_floor_passed'] and not a['observable_passed'] and not a['passed']
    raw[1,1]=-1e-8
    assert not p.assess_return(raw,[0.,360.],names,y,rtol=1e-7,atol=1e-12)['native_floor_passed']


def test_input_digest_is_exact_and_detects_mutation():
    names,y,raw=fixture();before=p.vector_sha(y);other=y.copy();other[0]=np.nextafter(other[0],2.)
    assert before==p.vector_sha(y.copy()) and before!=p.vector_sha(other)
    reset=p.reset_ligands(y,names,.01)
    assert reset[-2]==y[-2] and reset[-1]==y[-1] and reset[0]==.01/6.2


def test_raw_unexpected_return_saved_before_shape_rejection(tmp_path):
    names,y,raw=fixture();bad=np.array([[np.nan]],dtype=np.float32)
    p.save_array(tmp_path/'bad.npy',bad,tmp_path)
    assert np.load(tmp_path/'bad.npy',allow_pickle=False).dtype==bad.dtype
    with pytest.raises(ValueError):p.assess_return(bad,[0.,360.],names,y,rtol=1e-7,atol=1e-12)


def test_unchanged_pure_science_functions_and_solver_options():
    def defs(file):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(file.read_text()).body if isinstance(n,ast.FunctionDef)}
    a=defs(ROOT/'scripts/predict_ram_erk_v1.py');b=defs(ROOT/'scripts/predict_ram_erk_v2.py')
    for name in ['dose_nM','clock_indices','reset_ligands','compare_returns','media_contrasts','save_array']:
        assert a[name]==b[name],name
    assert p.TOLERANCES=={'standard':{'rtol':1e-7,'atol':1e-12},'tight':{'rtol':1e-9,'atol':1e-14}}
    assert p.prediction_contract()['returned_t0_consistency']=='per-run atol+rtol*maxabs; not an interpolation-error guarantee'


def test_nonfinite_or_wrong_expected_initial_cannot_pass():
    names,y,raw=fixture();bad=y.copy();bad[0]=np.nan
    for expected in [bad,y[:-1]]:
        with pytest.raises(ValueError):p.assess_return(raw,[0.,360.],names,expected,rtol=1e-7,atol=1e-12)
