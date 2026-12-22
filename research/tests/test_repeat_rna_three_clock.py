import numpy as np
from repeat_rna_three_clock import assay_fit, posterior_forecast
from repeat_rna_washout_history import retention


def test_two_intervals_identify_common_clearance_and_rate_scale_before_forecast():
    rates = np.geomspace(.04, .7, 151)
    curves = np.column_stack([retention(t, rates*1.6, .9) for t in (0.,1.,2.)])
    counts = np.stack([np.rint(.75*curves*1e7),np.full_like(curves,1e7)],axis=-1).astype(int)
    scale, clearance, _, _ = assay_fit(counts,rates,1.)
    np.testing.assert_allclose([scale,clearance],[1.6,.9],rtol=.007)
    y = posterior_forecast(counts,rates,1.,scale,clearance,.35,640,17)
    assert np.abs(y['median'] - .75*retention(4.,1.6*rates,.9)).mean() < .008


def test_posterior_handles_zero_converted_reads_and_preserves_input_order():
    counts = np.array([[[0,31],[0,28],[1,30]],[[23,34],[15,31],[12,37]]])
    rate = np.array([.2,.25])
    f = posterior_forecast(counts, rate, 2., 1., np.inf, .75, 160, 17)
    g = posterior_forecast(counts[::-1],rate[::-1],2.,1.,np.inf,.75,160,17)
    for k in ('mean','median'):
        assert np.isfinite(f[k]).all() and np.all((0 <= f[k]) & (f[k] <= 1))
        np.testing.assert_allclose(g[k][::-1],f[k])
