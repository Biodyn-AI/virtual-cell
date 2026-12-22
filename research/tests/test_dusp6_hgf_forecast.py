from pathlib import Path
import runpy

import pytest

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/predict_dusp6_hgf.py'


def test_fold_uses_a_contemporaneous_vehicle_for_each_readout():
    forecast = runpy.run_path(str(SCRIPT))['paired_folds']
    treated = dict(m_DUSP6_nM=[1,6,8], D_nmol=[5,4,9])
    vehicle = dict(m_DUSP6_nM=[1,2,4], D_nmol=[5,2,3])
    assert forecast(treated, vehicle) == dict(DUSP6_fold=[3.,2.], pERK_fold=[2.,3.])
    with pytest.raises(ValueError):
        forecast(treated, dict(m_DUSP6_nM=[1,0,4],D_nmol=vehicle['D_nmol']))
    with pytest.raises(ValueError):
        forecast(treated, dict(m_DUSP6_nM=[1,2],D_nmol=vehicle['D_nmol']))
