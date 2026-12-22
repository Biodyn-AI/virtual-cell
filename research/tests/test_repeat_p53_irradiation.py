import numpy as np
from repeat_p53_irradiation import grid


def test_native_brackets_are_early_only_and_missing_measurements_are_preserved():
    clock=np.arange(0.,1261,15);series=np.vstack([clock,clock**2,clock])
    series[2,26]=np.nan
    values, take = grid(series,clock)
    np.testing.assert_array_equal(take,[True,True,False])
    np.testing.assert_allclose(values[0],np.arange(360,1081,40),rtol=0,atol=1e-10)
    np.testing.assert_allclose(values[1,1],(2*390**2+405**2*4)/6,rtol=0,atol=1e-9)
    series[:,clock>1080]=1e20
    np.testing.assert_array_equal(grid(series,clock)[0],values)
