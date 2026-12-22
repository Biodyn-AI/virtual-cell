import numpy as np
from repeat_three_clock_temporal import estimate


class RepeatsLast:
    quantiles=[.1,.5,.9]
    def predict(self,groups,**kwargs):
        assert kwargs["prediction_length"]==1
        return [np.tile(x[:,-1,None,None],(1,3,1)) for x in groups]


def test_both_published_trajectory_inputs_forecast_exactly_the_next_clock():
    x=np.array([[1,2,4],[12,11,45],[100,91,92]])
    out=estimate(RepeatsLast(),"test",x,[[0,2],[1]])
    assert len(out)==8
    for v in out.values():np.testing.assert_allclose(v,0,atol=5e-7)
