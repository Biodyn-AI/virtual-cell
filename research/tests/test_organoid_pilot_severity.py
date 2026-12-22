from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_organoid_pilot_severity import make_fit, predict, remove_global_shift_and_scale


def test_order_independent_forecast_from_pilot_columns():
    center=np.linspace(-2,1,100); panel=np.array([5,12,70,94])
    symbols=np.array([f'g{i}' for i in range(len(center))])
    first=.4+center*1.1; second=.1+center*.9
    fit=make_fit(center,symbols,panel,first,second)
    incoming=np.stack([first,first*1.2+.4])
    a=predict(fit,symbols[panel],incoming[:,panel])
    b=predict(fit,symbols[panel][::-1],incoming[:,panel][:,::-1])
    assert np.allclose(a,b)
    assert np.allclose(a[0],second)
    assert not np.allclose(a[0],a[1])
    with pytest.raises(ValueError):predict(fit,symbols[panel][1:],incoming[:,panel][:,1:])


def test_removing_global_level_and_scale_keeps_gene_specific_departures():
    ref=np.tile([-1.,0.,1.],10)
    visit=np.array([2+3*ref,-1+4*ref])
    assert np.allclose(remove_global_shift_and_scale(visit,ref),0)
    visit[0,0]+=1
    assert np.linalg.norm(remove_global_shift_and_scale(visit,ref))>.5
