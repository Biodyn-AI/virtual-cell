"""Readback guards use synthetic NumPy attributes; no HDF5/LM imports."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT=Path(__file__).parents[1]/'scripts/read_lm_conformance_saved.py'


def module():
    spec=importlib.util.spec_from_file_location('saved_readback',SCRIPT)
    loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded);return loaded


@pytest.mark.parametrize('value',[np.uint32(4),np.array(4,dtype='<u4'),np.array([4],dtype='<u4')])
def test_true_scalar_or_length_one_uint32_attribute_decodes_exactly(value):
    assert module().uint32_attribute(value,4)==4


@pytest.mark.parametrize('value',[4,4.,True,None,'4',np.array([],dtype='<u4'),
    np.array([4,4],dtype='<u4'),np.array([[4]],dtype='<u4'),np.array([4],dtype='<u8'),
    np.array([4],dtype='<i4'),np.array([4.],dtype='<f8'),np.array([True]),np.array([5],dtype='<u4')])
def test_ambiguous_shape_type_or_wrong_native_count_is_rejected(value):
    with pytest.raises(ValueError):module().uint32_attribute(value,4)


def test_only_separately_frozen_readonly_reuse_of_failed_job_is_allowed():
    a=module()
    for plan in [{},{'status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED'},
                 {'status':'FROZEN_ROOT_REVIEWED','action':'rerun_native_engine'}]:
        with pytest.raises(ValueError):a.validate_plan(plan)


def test_script_exposes_no_engine_or_SSA_worker_mode():
    text=SCRIPT.read_text()
    assert 'lm.runSolver(' not in text and 'import lm\n' not in text
    assert 'choices=[\'prepare\',\'run\']' in text
