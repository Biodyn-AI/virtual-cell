import numpy as np
from repeat_p53_nutlin_population import other_cells, shared_model


def test_leave_out_cell_or_singleton_field():
    y=np.array([[0,1],[4,2],[8,0],[12,4.]],float)
    fields=np.array(["a","a","a","b"])
    mean=other_cells(y,fields)
    np.testing.assert_array_equal(mean[0],[6,1])
    np.testing.assert_array_equal(mean[3],y[:3].mean(axis=0))


def test_common_forecast_preserves_constant_signals():
    z=np.repeat([[3.],[7.],[5.]],19,axis=1);f=np.array(["f","f","f"])
    bank,design=shared_model(z,f,8.25,False)
    for pred in bank.values():np.testing.assert_allclose(pred,z[:,-1])
    assert np.isfinite(design).all()
