from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from forecast_osm_timed_production import split_kernel


def test_piecewise_gain_keeps_the_24h_stock_and_subsequently_replaces_it():
    first,second=split_kernel(60,[0,60,120],[1.,1.,1.],[0,30,60,90,120],60)
    assert np.allclose(first, [0,1-2**-.5,.5,.5*2**-.5,.25])
    assert np.allclose(second, [0,0,0,1-2**-.5,.5])
    assert np.allclose(1+first+second,2-np.exp2(-np.array([0,30,60,90,120])/60))
