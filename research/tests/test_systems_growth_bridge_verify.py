"""Cross-check the independent reader on a small crossed archive."""
import numpy as np
import pandas as pd
from scripts import systems_growth_bridge as m
from scripts import systems_growth_bridge_verify as audit


def test_independent_comparison_matches_fast_aggregates():
    rng = np.random.default_rng(77)
    n,m0 = 170,120
    raw = rng.uniform(-20,140,(n,2,3))
    rows = pd.DataFrame(raw.reshape(n,6),columns=['a0','a1','a2','b0','b1','b2'])
    rows['first'],rows['second'] = 'p','q'
    rows['dose_a'],rows['dose_b'] = 1,rng.integers(1,6,n)
    rows['line'],rows['date'] = rng.integers(2,7,n),rng.integers(0,4,n)
    rows.loc[n-1,'date'] = 77
    rows['response'] = rng.normal(85,20,n)
    rows.loc[m0:,'response'] = np.nan
    got,s = audit.direct(rows,m0)
    np.testing.assert_array_equal(s,raw[m0:].reshape(-1,6))
    line,day = (rows.groupby(['line']+k).ngroup().to_numpy() for k in ([],['date']))
    assert got['counts'][-1]==0
    z = {'counts':np.bincount(day[:m0],minlength=day.max()+1)[day[m0:]]}
    for mode in ('','uniform','rawpair'):
        value = m.votes(rows.response.to_numpy()[:m0]-m.baseline(raw[:m0]),
                    None if mode=='rawpair' else rows.dose_b.to_numpy()[:m0])
        h = np.ones((n,1)) if mode=='uniform' else m.states(raw)
        for key,group in [('line',line),('day',day)]:
            z[mode+key] = m.pool(group,h,value)
    for k in z:
        np.testing.assert_allclose(z[k],got[k],atol=1.e-13)
    p = rng.normal(50,5,(n-m0,10))
    w = np.full(20,.05)
    for mode in m.MODES:
        x,b = m.prior.src.design(p,s,m.features(z,mode),w,np.ones((len(s),1),bool),mode)
        b2,x2 = audit.rebuild(s,got,p,w,mode)
        np.testing.assert_allclose(x,x2,atol=2.e-11)
        np.testing.assert_allclose(b,b2,atol=2.e-11)


def test_registry_recovers_all_prior_draw_sets():
    from test_systems_growth_calibration import earlier
    from scripts import systems_growth_bridge_score as scorer
    levels = []
    lib = m
    for _ in range(7):
        levels = lib.NAMES+levels
        lib = lib.prior.src
    labels = earlier()+levels
    names,ix,groups = scorer.field(labels)
    recovered,entries,registry = audit.registry(labels)
    assert recovered==names and list(groups)==audit.KEYS
    np.testing.assert_array_equal(ix,[(g[0],g[-1]) for g in entries])
    for key,pool in zip(groups,registry,strict=True):
        np.testing.assert_array_equal(groups[key],pool)
