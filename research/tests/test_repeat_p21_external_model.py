import numpy as np
from repeat_p21_external_model import convex_weights, native_prior


def test_native_prior_is_invariant_to_area_and_respects_the_prespecified_native_columns():
    state=np.zeros((80,7));state[:,3]=np.arange(80);state[:,5]=np.arange(80);state[:,6]=np.arange(80)
    pred=native_prior(np.array([[.15,.15,0.],[.15,.15,1.],[.85,.85,.5]]),state)
    assert pred[0] == pred[1] and pred[2]>pred[0]


def test_source_weights_form_a_convex_average_and_favor_reliable_channel():
    y=np.linspace(.05,.95,30);bank=np.column_stack([y,1-y,y*0+.5])
    weights=convex_weights(bank,y)
    assert np.isclose(weights.sum(),1) and np.all(weights>=0) and weights[0]>weights[1]
