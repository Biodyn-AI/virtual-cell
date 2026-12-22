from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_organoid_adherent import format_forecast,query_rna


def test_format_weights_and_partial_corrected_target_axis():
    observed=np.array([[4.,9.,2.],[7.,5.,8.]],dtype='f4')
    center=np.array([1.,3.,1.]);reference=np.array([-2.,0.,1.])
    for w in [0,.25,.5,.75,1]:
        np.testing.assert_array_equal(format_forecast(observed,center,reference,w),
                                      (reference+w*(observed-center)).astype('f4'))
    with pytest.raises(ValueError):
        format_forecast(observed,center,reference,.99)


def test_input_permutation_imputes_only_known_missing_symbols():
    expected=np.array(['g1','g2','g3'])
    saved=np.array([False,True,False])
    aligned,missing=query_rna(dict(genes=['g3','g1'],tpm=[[20.,12.]]),expected,saved,[0.,9.,0.])
    np.testing.assert_array_equal(aligned,[[12.,9.,20.]])
    assert missing==['g2']
    with pytest.raises(ValueError):
        query_rna(dict(genes=['g2','g3'],tpm=[[3.,7.]]),expected,saved,[0.,9.,0.])
    with pytest.raises(ValueError):
        query_rna(dict(genes=['g3','g3'],tpm=[[3.,7.]]),expected,saved,[0.,9.,0.])


def test_anchored_winner_uses_its_own_locked_coefficient_and_shared_input_alignment(tmp_path):
    from predict_organoid_adherent import STUDY,anchored,predict
    d=tmp_path/'analyses'/STUDY;d.mkdir(parents=True)
    np.savez(d/'portable_parameters.npz',dome_anchor=[2.,4.],dome_weight=.375)
    signals=(np.array(['A','B']),np.array([[2.,7.]]),np.array([6.,3.]),np.zeros(2),np.array([0]),None,['X'])
    _,value,_,missing=anchored(tmp_path,signals)
    np.testing.assert_array_equal(value,[[.5,5.5]])
    assert missing==['X']
    with pytest.raises(ValueError):
        predict(tmp_path,{},weight=.5,mode='anchored_433')
    with pytest.raises(ValueError):
        predict(tmp_path,{},human2=True,mode='anchored_433')


def test_human2_adjusts_only_eligible_interventions_after_float32_format_forecast():
    from predict_organoid_adherent import apply
    genes=np.array(['A','B','C'])
    signal=np.array([[5.,3.,7.],[6.,5.,8.]],dtype='f4')
    center=np.array([1.,1.,1.]);reference=np.array([-2.,0.,1.])
    eligible=np.array([2,0]);correction=np.array([[-.125,.25],[.5,-1.]])
    fields=(genes,signal,center,reference,eligible,correction,[])
    _,updated,_,_=apply(fields,.5)
    base=format_forecast(signal,center,reference,.5)
    np.testing.assert_array_equal(updated[:,1],base[:,1])
    np.testing.assert_array_equal(updated[:,eligible],base[:,eligible]+correction)
