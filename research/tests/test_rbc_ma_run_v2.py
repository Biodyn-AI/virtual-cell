"""MA registration/pulse guards only; no RoadRunner import or JIT."""
import copy
import importlib.util
from pathlib import Path
import pytest
import vhcell
ROOT=Path(vhcell.__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('rbc_ma_driver_v2',ROOT/'scripts/run_rbc_ma_reference_v2.py')
driver=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(driver)


def test_pulse_changes_exactly_three_positive_source_coordinates():
    model={'species':{x:{'initial':v} for x,v in [('M_atp_c',1.7),('M_adp_c',.3),('M_pi_c',2.),('other',8.)]},'boundary':[]}
    before=copy.deepcopy(model)
    baseline=driver.initials(model,False);pulse=driver.initials(model,True)
    assert model==before and baseline['M_atp_c']==1.7
    assert {x for x in pulse if pulse[x]!=baseline[x]}=={'M_atp_c','M_adp_c','M_pi_c'}
    assert pulse['M_atp_c']==1.7-.1 and pulse['M_adp_c']==.3+.1 and pulse['M_pi_c']==2.+.1
    model['species']['M_atp_c']['initial']=.1
    with pytest.raises(ValueError):driver.initials(model,True)


def plan():
    return {'schema_version':1,'status':'FROZEN_FOR_REVIEW_NOT_EXECUTED','source_sha256':driver.XML_SHA,
        'JSON_sha256':driver.JSON_SHA,'limits':dict(driver.LIMITS),'criteria':dict(driver.CRITERIA),
        'time_grid':dict(driver.TIME_GRID),'conditions':list(driver.CONDITIONS),'input_sha256':{'fixture':'a'*64},
        'physical_units_inferred':False,'pulse':{'M_atp_c':-.1,'M_adp_c':.1,'M_pi_c':.1}}


def test_exact_source_coordinate_registration():driver.validate_plan(plan())


@pytest.mark.parametrize('field',['source_sha256','JSON_sha256','limits','criteria','time_grid','physical_units_inferred','pulse'])
def test_source_limits_or_units_cannot_be_silently_changed(field):
    p=plan()
    if field.endswith('sha256'):p[field]='0'*64
    elif field=='physical_units_inferred':p[field]=True
    elif field=='pulse':p[field]['M_atp_c']=-.2
    else:p[field]['unexpected']=1
    with pytest.raises(ValueError):driver.validate_plan(p)


def test_failed_job_retains_counterexample_and_second_invocation_changes_nothing(tmp_path,monkeypatch):
    import hashlib,json,numpy as np
    monkeypatch.setattr(driver,'ROOT',tmp_path);monkeypatch.setattr(driver,'PRIVATE',tmp_path/'private')
    (tmp_path/'private').mkdir();(tmp_path/'plan.json').write_text(json.dumps({'input_sha256':{'fixture':'a'*64}}))
    monkeypatch.setattr(driver,'authenticate',lambda pins:None)
    def fail(*args):
        folder=tmp_path/'private/ma_reference_v2';folder.mkdir();np.savez_compressed(folder/'counterexample.npz',trace=np.array([1.,float('nan')]))
        raise ValueError('Synthetic finite-state check failed')
    monkeypatch.setattr(driver,'_run',fail)
    with pytest.raises(ValueError,match='Synthetic'):driver.run('plan.json','b'*64,'fresh')
    failure=tmp_path/'fresh/failure.json';before=failure.read_bytes();receipt=json.loads(before)
    assert receipt['passed'] is False and receipt['input_and_protocol_pins_match_after_failure'] is True
    assert len(receipt['private_counterexample_artifacts'])==1
    with pytest.raises(ValueError,match='Fresh'):driver.run('plan.json','b'*64,'fresh')
    assert failure.read_bytes()==before


def test_v2_changes_only_declared_solver_tolerances_and_preserves_acceptance():
    old_spec=importlib.util.spec_from_file_location('v1_immutable',ROOT/'scripts/run_rbc_ma_reference.py')
    old=importlib.util.module_from_spec(old_spec);old_spec.loader.exec_module(old)
    expected={**old.CRITERIA,'standard_rtol':1e-9,'standard_atol':1e-14,'tight_rtol':1e-11,'tight_atol':1e-16}
    assert driver.CRITERIA==expected
    assert driver.PULSE==old.PULSE and driver.TIME_GRID==old.TIME_GRID and driver.LIMITS==old.LIMITS
    assert driver.XML_SHA==old.XML_SHA and driver.JSON_SHA==old.JSON_SHA
    import ast
    old_tree=ast.parse((ROOT/'scripts/run_rbc_ma_reference.py').read_text())
    new_tree=ast.parse((ROOT/'scripts/run_rbc_ma_reference_v2.py').read_text())
    for name in ['initials','source_profile','validate_plan','scaled_error','run_condition']:
        before=next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        after=next(n for n in new_tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False),name
