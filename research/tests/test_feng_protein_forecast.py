from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_feng_protein import relative_stocks


def test_timecourse_and_dose_keep_their_experimental_denominators():
    treatment = {'MYC':[2.,4.,8.],'phosphorylated_fraction':[.2,.3,.5]}
    control = {'MYC':[2.,3.,5.],'phosphorylated_fraction':[.2,.2,.25]}
    comparison = relative_stocks(treatment,control)
    assert comparison['own_T0']['MYC']==[1.,2.,4.]
    assert comparison['matched_untreated']['MYC']==pytest.approx([1.,4/3,8/5])
    np.testing.assert_allclose(comparison['matched_untreated']['phosphorylated_fraction'],[1.,1.5,2.])
    with pytest.raises(ValueError,match='baseline'):
        relative_stocks({'MYC':[2.,3.]},{'MYC':[0.,1.]})
