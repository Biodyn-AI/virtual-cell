from itertools import product
import numpy as np
from repeat_p21_missingness_bounds import contrast_bounds,report_bounds


def test_asymmetric_quantile_grid_has_the_exact_one_knot_extrema():
    levels = np.array([.15, .55, .91])
    a = np.array([[.2, .4, .75]])
    b = np.array([[.12, .55, .92]])
    y = np.unique(np.r_[0., a.ravel(), b.ravel(), 1.])[:, None]
    def risk(q):
        diff = y - q
        return np.maximum(levels * diff, (levels - 1) * diff).mean(1)
    diff = risk(b) - risk(a)
    lo, hi = contrast_bounds(a, b, levels)
    np.testing.assert_allclose([lo[0], hi[0]], [diff.min(), diff.max()])


def test_piecewise_extrema_cover_crossed_deciles_and_both_unbounded_tails():
    rng=np.random.default_rng(42);a=rng.normal(size=(5,9));b=rng.normal(size=(5,9))
    lo,hi=contrast_bounds(a,b)
    levels=np.arange(1,10)/10
    for i in range(len(a)):
        yy=np.r_[np.linspace(-18,18,2000),a[i],b[i],-1e4,1e4]
        losses=[]
        for q in (a[i],b[i]):
            residual=yy[:,None]-q;losses.append((np.abs(residual)/2+(levels-.5)*residual).mean(1))
        actual=losses[1]-losses[0]
        np.testing.assert_allclose([lo[i],hi[i]],[actual.min(),actual.max()],atol=1e-10)


def test_registered_envelope_is_exact_below_and_conservative_above():
    rng=np.random.default_rng(133);q=np.sort(rng.normal(size=(3,3,9)),axis=2)
    y=np.array([.5,np.nan,np.nan]);names=['mixture','rival','whole_kinetic_feature_removal']
    out=report_bounds(q,y,names)
    all_values=[]
    levels=np.arange(1,10)/10
    for first,second in product(np.unique(q[1]),np.unique(q[2])):
        dif=np.array([.5,first,second])[:,None,None]-q
        loss=np.maximum(levels*dif,(levels-1)*dif).mean((0,2))
        all_values.append(min(loss[1:])-loss[0])
    np.testing.assert_allclose(out['expanded']['sharp_lower'],min(all_values),atol=1e-12)
    assert out['expanded']['conservative_upper']>=max(all_values)-1e-12
