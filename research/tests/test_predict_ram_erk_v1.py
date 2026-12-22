"""Manufactured arrays only; no RoadRunner, target reader or real model call."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('ram_predictions',ROOT/'scripts/predict_ram_erk_v1.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)


def fixture():
    names=[*p.LIGANDS,'bound_complex','ppERKnuc']
    initial=np.arange(len(names),dtype=np.float64);initial[-2]=-1e-20
    return names,initial


def test_only_seven_free_ligands_reset_signed_complex_preserved():
    names,x=fixture();before=x.copy();y=p.reset_ligands(x,names,.3164)
    assert np.array_equal(x,before) and y[-2]==-1e-20 and y[-1]==x[-1]
    assert y[0]==pytest.approx(.3164/6.2)
    assert np.array_equal(y[1:7],np.zeros(6))


def test_reset_rejects_wrong_shape_or_identity_or_negative_dose():
    names,x=fixture()
    for a,b,d in [(x[:-1],names,0),(x,names[:-1]+[names[0]],0),(x,names,-1)]:
        with pytest.raises(ValueError):p.reset_ligands(a,b,d)
    with pytest.raises(ValueError):p.reset_ligands(x,[*names[:6],'other',*names[7:]],0)


def test_nominal_dose_conversion_and_clock_ordinals():
    assert p.dose_nM(31.64)==pytest.approx(31.64/6.2)
    assert p.clock_indices(31)==list(range(31,42))
    assert p.clock_indices(30)==list(range(30,41))
    with pytest.raises(ValueError):p.clock_indices(29)
    assert p.prediction_contract()['times_seconds']==list(range(0,3601,360))


def test_returned_state_and_grid_checks_and_strict_observable():
    names,x=fixture();x=p.reset_ligands(x,names,0);times=[0.,360.]
    raw=np.column_stack([times,np.tile(x,(2,1))])
    assert p.assess_return(raw,times,names,x)['passed']
    bad=raw.copy();bad[1,-1]=-1e-20
    a=p.assess_return(bad,times,names,x)
    assert not a['passed'] and a['native_floor_passed'] and not a['observable_passed']
    bad=raw.copy();bad[1,1]=-1e-8;assert not p.assess_return(bad,times,names,x)['passed']
    bad=raw.copy();bad[1,0]=359
    with pytest.raises(ValueError):p.assess_return(bad,times,names,x)


def test_full_native_convergence_includes_nonobservable_state():
    names,x=fixture();a=np.column_stack([[0.,360.],np.tile(x,(2,1))]);b=a.copy()
    assert p.compare_returns(a,b,names)['passed']
    b[1,1]=1.;assert not p.compare_returns(a,b,names)['passed']


def test_raw_invalid_shape_dtype_nonfinite_saved_before_rejection(tmp_path):
    names,x=fixture();raw=np.array([[np.nan,3]],dtype=np.float32)
    info=p.save_array(tmp_path/'bad.npy',raw,tmp_path)
    stored=np.load(tmp_path/'bad.npy',allow_pickle=False)
    assert stored.dtype==raw.dtype and stored.shape==raw.shape and stored.tobytes()==raw.tobytes()
    assert info['dtype']==raw.dtype.str
    with pytest.raises(ValueError):p.assess_return(stored,[0.,360.],names,x)


def test_withdrawal_standard_and_tight_carry_are_separate_copies():
    names,x=fixture();a=x.copy();b=x.copy();a[-1]=1;b[-1]=2
    aa=p.reset_ligands(a,names,1);bb=p.reset_ligands(b,names,1)
    assert aa[-1]==1 and bb[-1]==2 and aa[-2]==bb[-2]==-1e-20
    aa[-1]=99;assert a[-1]==1 and b[-1]==2


def test_forecast_rows_use_tight_media_contrast_and_zero_control():
    y=np.arange(99,dtype=float).reshape(9,11)
    contrast=p.media_contrasts(y)
    assert contrast.shape==(8,11) and np.array_equal(contrast[0],y[1]-y[0])
    assert np.array_equal(y[0]-y[0],np.zeros(11))


def test_byte_bound_and_model_only_contract():
    assert (36*(11*1197*8+128)+2*(2*1197*8+128)+2*65536+40*4096)<8*1024**2
    c=p.prediction_contract()
    assert c['observer']=='ppERKnuc' and c['counter_count']==0 and c['state_count']==1196
    assert c['tolerances']['tight']=={'rtol':1e-9,'atol':1e-14}


def test_contract_does_not_alias_frozen_tolerance_constants():
    c=p.prediction_contract();c['tolerances']['standard']['rtol']=123
    assert p.TOLERANCES['standard']['rtol']==1e-7


def test_raw_ceiling_reserves_failure_metadata_space(tmp_path,monkeypatch):
    raw=np.zeros(8*1024**2-128*1024,dtype=np.uint8)
    with pytest.raises(ValueError):p.save_array(tmp_path/'near_cap.npy',raw,tmp_path)
    assert not (tmp_path/'near_cap.npy').exists()
