from pathlib import Path
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_receiving_window_excludes_future_readings_and_zero_padding():
    from rb_cdk2_cross_lab import measurement
    assert measurement([0,0,.9,1.,1.1,90,90],4)==pytest.approx(1.)
    assert measurement([0,0,0,1.,1.1,90,90],4) is None


def test_age_interpolation_is_continuous_and_honors_exact_age():
    from rb_cdk2_cross_lab import interpolate
    beta={"age":[0.,1.,2.,3.,4.]}
    probabilities=interpolate(np.array([6.,9.,12.]),np.array([1.,1.,1.]),beta)["age"]
    assert probabilities[0]==.5
    assert probabilities[1]==pytest.approx((probabilities[0]+probabilities[2])/2)


def test_matched_concordance_counts_only_pairs_of_same_clock_and_same_age():
    from rb_cdk2_paired import concordance
    rows=[{"hour":0,"age":6},{"hour":0,"age":6},{"hour":0,"age":6},{"hour":0,"age":12}]
    result=concordance(rows,[False,True,True,False],[.25,.75,.25,1.])
    assert result=={"pairs":2,"groups":1,"auc":.75}
