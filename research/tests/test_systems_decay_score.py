"""Paired error and eligibility checks before the sealed RNA clock comparison."""
import numpy as np
import pytest
from scripts import systems_decay_score as sc


def test_groups_exclude_mixtures_using_nominee():
    (names,spec),groups = sc.field()
    assert len(spec)==len(names)==715
    counts = {k:len(v) for k,v in groups['routes'].items()}
    assert counts==dict(field=651,own_pairs=63,single=21,controls=176)
    for k,v in groups['routes'].items():
        assert all(('routes' in names[i])==(k=='own_pairs') for i in v)
    control = [names[i] for i in groups['routes']['controls']]
    assert 'unrestricted' in control and 'linear' not in control and 'pooled_boost' in control


def test_panels_keep_unsupported_and_common_observed():
    y = np.arange(20.).reshape(5,4)
    y[0,2] = y[1,0] = y[2,1] = np.nan
    valid = np.array([True,False,True,True,True])
    a = sc.panels(y,valid,0)
    np.testing.assert_equal(a['all'],[1,0,1,1,1])
    np.testing.assert_equal(a['reference'],[1,0,1,1,1])
    np.testing.assert_equal(a['common'],[0,0,0,1,1])
    assert sc.panels(y,valid,2)['all'].sum()==4


def test_raw_error_and_factor_two():
    y = np.array([3.,2.,4.,5.])
    estimates = np.stack((y+[-1.,-2.,1.,0.],np.ones(4)))
    r = sc.metrics(['x','flat'],estimates,y)
    assert r['x']['within_two']==.75 and r['x']['bias']==-.5
    assert r['x']['mae']==1.
    assert r['flat']['spearman'] is None


def test_reselection_close_to_naive():
    rng = np.random.default_rng(42)
    n = 20
    chrom = np.repeat(['1','2','X','8'],5)
    y,p = rng.normal(size=n),rng.normal(size=(22,n))
    field,groups = sc.field()
    values,counts,roster = sc.aggregate(y,p,chrom,field)
    trials = sc.compare(values,counts,field[0],22,groups,100,741)['routes']
    full = next(r for r in trials if r['comparison']=='field')
    single = next(r for r in trials if r['comparison']=='single')
    curves = np.stack([w*p[i]+(1-w)*p[j] for i,j,w in field[1]])
    losses = abs(curves-y)
    for key,row in [('field',full),('single',single)]:
        def margin(mask):
            e = losses[:,mask].mean(1)
            return min(e[groups['routes'][key]])-e[0]
        np.testing.assert_allclose(row['omissions'],[margin(chrom!=c) for c in roster],atol=1.e-14)
        assert row['gain']==pytest.approx(margin(np.ones(n,bool)))
    assert sc.repeat([dict(comparison='controls',gain=.01)])
    assert not sc.repeat([dict(comparison='fixed',gain=.2)])
