"""Manufactured stocks and dense inputs only."""
import math
from pathlib import Path
import runpy

import numpy as np
import pytest


runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/predict_egf_glycolysis.py'))


def test_folds_retain_small_sign_and_zero_status():
    fold = runner['logratio']
    assert fold(2., 1.) == 1.
    assert fold(1., 2.) == -1.
    assert fold(math.nextafter(1., 2.), 1.) > 0
    assert fold(0., 0.) is None
    for pair in [(0., 1.), (1., 0.), (-1., 1.), (math.nan, 1.)]:
        with pytest.raises(ValueError):
            fold(*pair)


def test_entitywise_forecast_preserves_time_precision_and_spread():
    names = ['ATP', 'F26BP']
    def make(dose, precision, values):
        return dict(dose_nM=dose, precision=precision, hours=[24, 48], states=[[*v, 3., 8e-19] for v in values])
    cases = [make(0, grade, [(1., 0.), (2., 0.)]) for grade in ('standard','tight')]
    cases += [make(1.56, 'standard', [(2.,0.),(4.,0.)]), make(1.56, 'tight', [(4.,0.),(2.,0.)])]
    answer = runner['forecast_stocks'](names,cases)
    assert answer['ATP']['tight_log2_EGF_over_vehicle'] == [2., 0.]
    assert answer['ATP']['abs_standard_tight_spread_log2'] == [1., 1.]
    assert answer['F26BP']['tight_log2_EGF_over_vehicle'] == [None, None]


def test_mixed_stock_and_molecule_meter_have_separate_tolerances():
    ref=np.full((29,2),1e-3); ref[28,:]=2e-21
    returned=ref.copy(); returned[28,1]+=2e-26
    stock, meter=runner['metabolic_error'](np,returned,ref)
    assert stock==0 and .6<meter<.7
    returned[28,1]=ref[28,1];returned[0,0]+=2e-7
    stock,meter=runner['metabolic_error'](np,returned,ref)
    assert stock>1 and meter==0


def test_dense_curve_samples_native_seconds_and_named_coordinates():
    calls=[]
    def dense(t):
        calls.append(t)
        return [-25., 20.+t, 2.+t]
    def law(m,E,**kw):
        assert kw['source_volume'] == 1e-12
        return m*E
    q=runner['birth_curve'](dense, 2, 1, law, dict(source_volume=1e-12), 60.)
    assert q(30.)==32.*50. and calls==[30.]
    with pytest.raises(ValueError):
        q(61.)
