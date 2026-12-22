"""Synthetic array/domain/lifecycle fixtures; never construct a cell model."""
import importlib.util
from pathlib import Path
import json
import numpy as np
import pytest

ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('upr_engineering',ROOT/'src/vhcell/upr_engineering.py')
upr=importlib.util.module_from_spec(spec);spec.loader.exec_module(upr)


def fixture():
    species=['mXbp1u','IRE1A','PERKA','GADD34','ATF6p50','Xbp1s','ATF4','CHOP']
    assignments=[*upr.FREE_ALIASES,'eIF2a']
    parameters=dict(n=4,krcSplice=1,kphos=5,kdephos=.5,CReP=.1,J=.001,K=.001,eIF2aT=1,
        kATF4=.1,nh=2,extPERK=0,krcWFS=1,krcXU=5,basalXBP=1,kmAtfsXBP=10,
        krcBiP=5,basalBiP=1,kmXbp=10,kmAtfsBiP=1,krcCHOP=1,kmAtff=.05,kmAtfs=.1,
        krcGADD34=1,kmChop=.05,kmbc=.03)
    profile={'species':species,'assignments':assignments,'reactions':['birth'],'parameters':parameters}
    values=np.ones((2,len(species)+len(assignments)+1),dtype=np.float64)
    return profile,values


def test_valid_inputs_and_full_comparison():
    p,x=fixture();a=upr.assess(x,p,expected_rows=2)
    assert a['passed'] and a['engineering_passed'] and a['domain_passed']
    assert upr.compare(x,x,p)['passed']


def test_generic_floor_and_literal_domain_are_distinct():
    p,x=fixture();x[0,p['species'].index('PERKA')]=-1e-20
    a=upr.assess(x,p,expected_rows=2)
    assert a['engineering_passed'] and not a['domain_passed'] and not a['passed']
    assert a['domains']['strict_inputs']['fGK_v']['minimum']<0


def test_free_alias_tiny_negative_is_reported_not_clipped():
    p,x=fixture();i=len(p['species']);x[0,i]=-1e-20;before=x.copy()
    a=upr.assess(x,p,expected_rows=2)
    assert a['engineering_passed'] and not a['domain_passed']
    assert a['free_aliases']['negative_count']==1
    assert np.array_equal(x,before)


def test_native_floor_and_fraction_bounds():
    p,x=fixture();x[0,0]=-1e-8
    assert not upr.assess(x,p,expected_rows=2)['engineering_passed']
    p,x=fixture();x[0,len(p['species'])+p['assignments'].index('eIF2a')]=1.1
    assert not upr.assess(x,p,expected_rows=2)['engineering_passed']


def test_domain_rejects_negative_hill_denominator():
    p,x=fixture();x[:,p['species'].index('CHOP')]=-100
    assert not upr.assess(x,p,expected_rows=2)['domains']['denominators']['passed']


def test_nonfinite_and_shape_reject():
    p,x=fixture();x[0,0]=float('nan')
    with pytest.raises(ValueError):upr.assess(x,p,expected_rows=2)
    with pytest.raises(ValueError):upr.assess(x[:,:-1],p,expected_rows=2)


def test_all_columns_compared_and_grid_not_implicit():
    p,x=fixture();y=x.copy();y[0,-1]+=1
    assert not upr.compare(x,y,p)['passed']
    with pytest.raises(ValueError):upr.compare(x,x[:1],p)


def test_zero_zero_fGK_branch_is_not_divided():
    p,x=fixture();p['parameters']['CReP']=0;x[:,p['species'].index('GADD34')]=0
    x[:,p['species'].index('PERKA')]=0
    a=upr.assess(x,p,expected_rows=2)
    assert a['domains']['fGK_zero_zero_samples']==2
    assert a['domains']['denominators']['passed']


def test_journal_keeps_invalid_raw_before_assessment(tmp_path):
    p,x=fixture();x[0,0]=float('nan')
    path=tmp_path/'raw.npy';upr.save_raw(path,x,maximum_bytes=1048576)
    assert np.isnan(np.load(path,allow_pickle=False)[0,0])
    with pytest.raises(ValueError):upr.assess(x,p,expected_rows=2)
    with pytest.raises(FileExistsError):upr.save_raw(path,x,maximum_bytes=1048576)


def test_full_journal_static_size_bound():
    assert 8*(101*101*8+128)+65536+9*4096<1048576


def test_failure_payload_remains_strict_json():
    assert json.loads(json.dumps(upr.json_safe({'a':np.float64(np.inf),'b':np.nan}),allow_nan=False))=={'a':'inf','b':'nan'}


def test_wrong_shape_and_dtype_preserved_before_rejection(tmp_path):
    p,x=fixture()
    for name,raw in [('shape',x[:1]),('dtype',x.astype(np.float32))]:
        path=tmp_path/(name+'.npy');upr.save_raw(path,raw,maximum_bytes=1048576)
        stored=np.load(path,allow_pickle=False)
        assert stored.dtype==raw.dtype and stored.shape==raw.shape and stored.tobytes()==raw.tobytes()
        with pytest.raises(ValueError):upr.assess(stored,p,expected_rows=2)


def test_journal_oversize_or_object_fails_without_false_preservation(tmp_path):
    with pytest.raises(ValueError):upr.save_raw(tmp_path/'object.npy',np.array([object()]),maximum_bytes=1048576)
    with pytest.raises(ValueError):upr.save_raw(tmp_path/'big.npy',np.ones(2048),maximum_bytes=1024)
    assert not list(tmp_path.glob('*.npy'))


def test_returned_time_grid_is_preserved_then_checked(tmp_path):
    p,x=fixture();grid=np.array([0.,1.]);raw=np.column_stack((grid,x));raw[1,0]=1.01
    upr.save_raw(tmp_path/'time.npy',raw)
    with pytest.raises(ValueError):upr.returned_values(raw,grid,x.shape[1])
    raw[1,0]=1.;assert np.array_equal(upr.returned_values(raw,grid,x.shape[1]),x)


def launcher():
    import sys
    sys.path.insert(0,str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('upr_launcher',ROOT/'scripts/launch_upr_engineering_v1.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_exact_plan_rejects_unregistered_flags_and_limits():
    import copy
    launch=launcher();worker=__import__('run_upr_engineering_v1')
    p={'schema':'upr_engineering_plan_v1','status':'FROZEN','grid':worker.GRID,'cases':worker.CASES,
        'criteria':worker.CRITERIA,'strict_domain_inputs':list(worker.STRICT_INPUTS),'limits':worker.LIMITS,
        'phase_files':list(worker.PHASE_FILES),'run_directory':str(worker.JOB.relative_to(ROOT)),
        'private_journal':str(worker.JOURNAL),'profile':{'species':list(range(27)),'assignments':list(range(11)),'reactions':list(range(62))}}
    worker.require_plan(p)
    for field,value in [('schema','old'),('cases',[]),('status','DRAFT'),('private_journal','/tmp/alias')]:
        q=copy.deepcopy(p);q[field]=value
        with pytest.raises(ValueError):worker.require_plan(q)
    q=copy.deepcopy(p);q['limits']['RSS_bytes']+=1
    with pytest.raises(ValueError):worker.require_plan(q)


def test_resource_guards_include_remaining_private_and_live_floor():
    launch=launcher();memory=8*1024**3
    launch.check_limits(0,900000000,1500000000,memory,0)
    with pytest.raises(ValueError):launch.check_limits(0,900000000,1200000000,memory,0)
    with pytest.raises(ValueError):launch.check_limits(393217,900000000,1500000000,memory,0)
    with pytest.raises(ValueError):launch.check_limits(0,900000000,1500000000,7*1024**3-1,0,prelaunch=True)
    with pytest.raises(ValueError):launch.require_approvals({})


def test_l2_omitted_constant_attribute_uses_true_default():
    import xml.etree.ElementTree as ET
    launcher();worker=__import__('run_upr_engineering_v1')
    rows=ET.fromstring('<parameters><parameter id="implicit" value="2"/><parameter id="explicit" value="3" constant="true"/><parameter id="assignment" value="0" constant="false"/></parameters>')
    assert worker.parameter_constants(rows)=={'implicit':2.,'explicit':3.}
