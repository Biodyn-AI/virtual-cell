"""Only validate future tiny-engine fixture inputs; never import a native LM."""
import importlib.util
from pathlib import Path

import pytest
import vhcell

ROOT=Path(vhcell.__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('lm_conformance_plan',ROOT/'scripts/plan_lm_conformance.py')
planner=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(planner)


def valid():
    return {'seed':20261117,'replicate':1,'max_steps':1000,'max_time_s':5.0,
            'write_interval_s':0.05,'hook_interval_s':0.01,'initial_counts':[0,1,17]}


def test_small_fixture_has_explicit_nonzero_seed_and_positive_write_interval():
    planner.validate_fixture(valid())


@pytest.mark.parametrize('key,value',[
    ('seed',0),('seed',True),('seed',2**31),('seed',-1),('replicate',0),
    ('write_interval_s',0),('write_interval_s',float('nan')),('write_interval_s',float('inf')),
    ('hook_interval_s',0),('max_time_s',-1),('max_steps',0),
    ('initial_counts',[-1]),('initial_counts',[2**31]),('initial_counts',[False]),('initial_counts',[1.5])])
def test_unsafe_or_ambiguous_fixture_inputs_are_rejected(key,value):
    fixture=valid();fixture[key]=value
    with pytest.raises(ValueError):planner.validate_fixture(fixture)


def test_largest_signed_recordable_count_remains_supported():
    fixture=valid();fixture['initial_counts']=[2**31-1]
    planner.validate_fixture(fixture)
