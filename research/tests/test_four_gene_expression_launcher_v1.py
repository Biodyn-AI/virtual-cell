"""Bounded future-output accounting for the new source-only worker."""
import importlib.util
from pathlib import Path
import pytest
P=Path(__file__).parents[1]/'scripts/launch_four_gene_expression_v1.py'
s=importlib.util.spec_from_file_location('four_launcher',P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
POLICY={'open_phases':{'four_gene_expression_v1':{'maximum_complete_project_bytes':163840,'remaining_bytes':163840},
 'docs':{'remaining_bytes':8192},'metadata':{'remaining_bytes':16384}},'reserved_future_output_bytes':20480}
def call(**changes):
 args={'code':65536,'project':1073000000,'free':1300000000,'memory':8*1024**3,'private':500000,'prelaunch':True}
 args.update(changes);return m.budget_forecast(POLICY,**args)
def test_credits_only_current_phase_actual_bytes():
 r=call();assert r['remaining_project_bytes']==98304+8192+16384+20480
 assert r['remaining_private_bytes']==1048576-500000
@pytest.mark.parametrize('changes',[{'code':163841},{'private':1048577},{'project':1073741823},
 {'free':1073741824},{'memory':6*1024**3}])
def test_each_hard_boundary_rejects_before_launch(changes):
 with pytest.raises(ValueError):call(**changes)
def test_live_memory_floor_differs_from_prelaunch():
 assert call(memory=6*1024**3,prelaunch=False)
 with pytest.raises(ValueError):call(memory=6*1024**3,prelaunch=True)
