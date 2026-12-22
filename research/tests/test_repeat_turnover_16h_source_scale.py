import numpy as np
from repeat_turnover_16h_source_scale import scale_adjusted


def test_shared_proteins_recover_multiplicative_and_additive_rate_changes():
    base=np.linspace(.035,.095,60)
    rates=base[:,None]*[.5,1,2]+[.01,0,-.01]
    rates[:3,0]=np.nan
    pred,info=scale_adjusted(np.exp(-16*rates))
    np.testing.assert_allclose(info['scale'],[.5,1,2],atol=1e-12)
    np.testing.assert_allclose(info['offset'],[.02,0,-.005],atol=1e-12)
    np.testing.assert_allclose(pred['scale_unshrunk'],np.exp(-16*base),atol=1e-12)


def test_all_equal_spans_have_identity_calibration():
    rates=np.repeat(np.linspace(.015,.07,60)[:,None],3,axis=1)
    pred,info=scale_adjusted(np.exp(-16*rates))
    assert np.isfinite(pred['scale_nominee']).all()
    np.testing.assert_allclose(info['scale'],1)
    np.testing.assert_allclose(info['offset'],0,atol=1e-14)
