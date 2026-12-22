"""Bounded future-output accounting for the eight-owner resource worker."""
import importlib.util
from pathlib import Path
import pytest
P=Path(__file__).parents[1]/'scripts/launch_four_gene_resources_v1.py'
s=importlib.util.spec_from_file_location('four_launcher',P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
POLICY={'open_phases':{'four_gene_resources_v1':{'maximum_complete_project_bytes':163840,'remaining_bytes':163840},
 'docs':{'remaining_bytes':8192},'metadata':{'remaining_bytes':8192}},'reserved_future_output_bytes':0,
 'maximum_project_path_visible_bytes':1073807360,'minimum_filesystem_free_bytes':1073741824}
def call(**changes):
 args={'code':65536,'project':1073000000,'free':1300000000,'memory':8*1024**3,'private':500000,'prelaunch':True}
 args.update(changes);return m.budget_forecast(POLICY,**args)
def test_credits_only_current_phase_actual_bytes():
 r=call();assert r['remaining_project_bytes']==98304+8192+8192
 assert r['remaining_private_bytes']==3145728-500000
@pytest.mark.parametrize('changes',[{'code':163841},{'private':3145729},{'project':1073807359},
 {'free':1073741824},{'memory':6*1024**3}])
def test_each_hard_boundary_rejects_before_launch(changes):
 with pytest.raises(ValueError):call(**changes)
def test_live_memory_floor_differs_from_prelaunch():
 assert call(memory=6*1024**3,prelaunch=False)
 with pytest.raises(ValueError):call(memory=6*1024**3,prelaunch=True)
def test_reads_declared_project_cap_without_weakening_filesystem_floor():
 assert call(project=1073750000,code=163840)
 with pytest.raises(ValueError):call(project=1073750000,code=163840,free=1073741824)
