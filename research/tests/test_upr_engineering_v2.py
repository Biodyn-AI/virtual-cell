"""V2 integration-only refinement guards, without engine imports or calls."""
import copy
import importlib.util
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('upr_v2',ROOT/'scripts/run_upr_engineering_v2.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
import run_upr_engineering_v1 as old


def test_only_four_local_integration_tolerances_change_without_mutation():
    before=copy.deepcopy(old.CRITERIA)
    assert w.CRITERIA is not old.CRITERIA
    assert {k for k in before if w.CRITERIA[k]!=before[k]}=={'standard_rtol','standard_atol','tight_rtol','tight_atol'}
    assert [w.CRITERIA[k] for k in ['standard_rtol','standard_atol','tight_rtol','tight_atol']]==[1e-10,1e-13,1e-12,1e-15]
    assert old.CRITERIA==before and old.CRITERIA['standard_rtol']==1e-7


def test_frozen_scientific_helpers_and_scope_are_reused():
    assert w.assess is old.assess and w.compare is old.compare and w.save_raw is old.save_raw
    assert w.returned_values is old.returned_values
    assert w.GRID==old.GRID and w.CASES==old.CASES
    assert {k:v for k,v in w.LIMITS.items() if k!='complete_phase_bytes'}=={k:v for k,v in old.LIMITS.items() if k!='complete_phase_bytes'}
    assert w.LIMITS['complete_phase_bytes']==262144
    assert w.STRICT_INPUTS==old.STRICT_INPUTS and w.SOURCE_SHA==old.SOURCE_SHA
    assert w.JOURNAL!=old.JOURNAL and w.JOB!=old.JOB


def test_fixed_failed_history_is_required_and_mutation_rejected(tmp_path,monkeypatch):
    name='prior.json';path=tmp_path/name;path.write_text('original')
    expected=w.sha(path);monkeypatch.setattr(w,'ROOT',tmp_path)
    monkeypatch.setattr(w,'FIXED_HISTORY',{name:expected})
    w.require_history({name:expected})
    path.write_text('changed')
    with pytest.raises(ValueError):w.require_history({name:expected})
    with pytest.raises(ValueError):w.require_history({name:'substituted'})
