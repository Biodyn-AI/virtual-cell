"""Small synthetic guard checks; no cell model, private data or LP."""
import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('source_launcher_v1',ROOT/'scripts/launch_analytic_source_binding_v1.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)


def policy():
 return {'open_phases':{'analytic_source_binding_v1':{'maximum_complete_project_bytes':1000},'other':{'remaining_bytes':200}},
  'reserved_future_output_bytes':100,'maximum_project_path_visible_bytes':10000,'minimum_filesystem_free_bytes':5000}


def test_complete_forecast_reserves_other_phases_and_private():
 p=policy();r=launcher.budget_forecast(p,code=400,project=5000,free=20000000,memory=8*1024**3,private=100)
 assert r['remaining_project_bytes']==900
 assert r['remaining_private_bytes']==4194304-100


@pytest.mark.parametrize('field,value', [('code',1001),('private',4194305),('memory',5*1024**3),('project',9500),('free',5000)])
def test_actual_caps_reject(field,value):
 inputs={'code':400,'project':5000,'free':20000000,'memory':8*1024**3,'private':100};inputs[field]=value
 with pytest.raises(ValueError):launcher.budget_forecast(policy(),**inputs)


def test_prelaunch_and_live_memory_floors_are_distinct():
 inputs={'code':400,'project':5000,'free':20000000,'memory':int(6.5*1024**3),'private':100}
 launcher.budget_forecast(policy(),**inputs)
 with pytest.raises(ValueError):launcher.budget_forecast(policy(),**inputs,prelaunch=True)


def test_live_probe_throttles_expensive_floor_sample_but_never_cpu_rss():
 calls=[];clock=[0.0]
 guard=launcher.LiveGuard(lambda:(calls.append('fast') or (100,2.0)),lambda:(calls.append('floor') or {'free':1}),
  maximum_cpu=10,maximum_rss=1000,clock=lambda:clock[0])
 guard();clock[0]=.1;guard();clock[0]=1.;guard()
 assert calls==['fast','floor','fast','fast','floor']
 assert guard.cpu_peak==2.0 and guard.rss_peak==100


@pytest.mark.parametrize('reading',[(100,11.),(1001,2.)])
def test_fast_cpu_and_rss_failure_never_waits_for_floor_sampling(reading):
 guard=launcher.LiveGuard(lambda:reading,lambda:pytest.fail('floor called after fast failure'),maximum_cpu=10,maximum_rss=1000)
 with pytest.raises(ValueError):guard()


def test_other_registered_private_caches_remain_reserved():
 p=policy();p['new_private_caches']={str(launcher.PRIVATE):4194304,'another_owned_cache':20000000}
 inputs={'code':400,'project':5000,'free':20000000,'memory':8*1024**3,'private':100}
 with pytest.raises(ValueError):launcher.budget_forecast(p,**inputs)
 inputs['free']=50000000
 assert launcher.budget_forecast(p,**inputs)['other_reserved_private_bytes']==20000000


def test_source_launcher_uses_its_own_registered_private_journal():
 assert launcher.PRIVATE==Path('/home/ubuntu/.cache/vhcell-analytic-source-binding-v1')
 assert launcher.APPROVALS==('results/analytic_source_binding_root_review_v1.json','results/analytic_source_binding_prelaunch_review_v1.json')
