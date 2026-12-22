import numpy as np
from repeat_native_growth_blank import resolve


def test_blank_registered_channel_does_not_create_zero_count_pseudo_outcome():
    information=[{"channel":n,"nonzero":0} for n in range(1,5)]
    out=resolve(information,names=["fit","other"],forecasts=np.array([.1,.2]),
                counts=np.array([11.,12.]),count24=10,spots=13)
    assert out["registered_tiff"]["status"]=="unevaluable"
    assert out["registered_tiff"]["measured_count"] is None
    assert out["trackmate_descriptive"]["count"]["other"]["rank"]==1
    assert out["independent_primary_success"] is False
