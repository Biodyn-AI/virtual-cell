from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from metabolic_lactate_flux import forecasts, line_name


def test_carbon_coupling_limit_and_scale_transfer():
    x=np.array([[1,.3,.1],[2,.5,.2],[3,.6,.4],[4,.7,.3],[5,.8,.4]],float)
    q=x[:3]*7
    p,meta=forecasts(x,x[:,0]*3,q,7.)
    np.testing.assert_allclose(p["bounded_yield"],2*q[:,0])
    np.testing.assert_allclose(p["uncapped_yield"],3*q[:,0])
    assert np.std(p["coupling_disabled"])==0
    assert meta["uncapped_yield"]==3


def test_aliases_match_lung_models_not_distinct_hcc_names():
    assert line_name("LC_NCI_H322M",True)==line_name("H322")
    assert line_name("LC_A549_ATCC",True)==line_name("A549")
    assert line_name("HCC-44")!=line_name("H44")
