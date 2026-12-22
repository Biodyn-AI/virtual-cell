"""998. Challenge a separate reconstruction of all new estimates."""
import numpy as np
from test_systems_growth_copula import earlier,sample,m,score
from scripts import systems_growth_copula_verify as check


def test_rebuild_registry():
    labels = earlier()+m.prior.src.NAMES+check.NAMES
    names,columns,groups = score.field(labels)
    literal,members,subsets = check.registry(labels)
    assert names==literal and check.NAMES==m.NAMES
    assert list(groups)==check.KEYS
    np.testing.assert_array_equal(columns,[(item[0],item[-1]) for item in members])
    for key,index in zip(groups,subsets,strict=True):
        np.testing.assert_array_equal(groups[key],index)


def test_other_feature_construction():
    d,q = sample()
    donors = [d[:5],d[2:10],d[-4:]]
    shared = {code:np.mean([m.moment(z,code) for z in donors],axis=0)
              for code in ('full','metric','displaced')}
    alt = np.mean([check.moments(z) for z in donors],axis=0)
    np.testing.assert_allclose(alt,list(shared.values()),atol=1.e-12)
    here = check.predict(d,q,alt)
    for k,mode in enumerate(m.BLOCKS):
        target = m.shifts(d,q,shared.get(mode,shared['full']),mode)
        np.testing.assert_allclose(here[k],target,atol=1.e-11)


def test_projection_and_stationarity():
    rng = np.random.default_rng(998)
    a = rng.normal(3.,7.,(160,20))
    p = rng.normal(65.,10.,(160,10))
    n = np.arange(160)%37
    w = np.full(120,1./120)
    site = np.arange(120)%2==1
    errors = rng.normal(size=(120,4))
    readings = rng.normal(61.,14.,(160,6))
    for mode in m.MODES:
        z,b = m.design(a,p,readings,n,w,mode)
        beta = m.fit.solve(z[:120],errors,w,site,True)
        delta,summary = check.fit_check(mode,a,p,readings,n,w,site,errors,b,beta)
        np.testing.assert_allclose(delta,z[120:]@beta,atol=1.e-10)
        assert summary['gradient']<1.e-7


def test_posthoc_leader():
    # Nominee error has been subtracted from all columns, and must cancel.
    g = np.array([[-.1,-.15],[-1.,-1.2],[-1.,-2.],[-1.,-.8],[2.,2.2],[1.,.1]])
    out = check.leader_change(g,3)
    np.testing.assert_allclose(out['point'],.05)
    np.testing.assert_allclose(out['worst'],.2)
    assert out['nonpositive']==0
    np.testing.assert_allclose(out['interval'],np.quantile([-.2,-.2,.9],[.0125,.9875]))


def test_even_repeat_median_and_near_ties():
    # 63.26 vs the midpoint of 102.06 and 24.46 differ by a single floating
    # point step if we average the middle order statistics before ranking.
    import pandas as pd
    x = pd.DataFrame({'a':[63.26,102.06,24.46,63.26]})
    groups = x.groupby([0,1,1,2])
    expected = [63.26,np.mean([102.06,24.46]),63.26]
    assert expected[1]>expected[0]
    np.testing.assert_array_equal(check.middle(groups).a,expected)
    assert groups.quantile(.5).a.iloc[1]==expected[0]
