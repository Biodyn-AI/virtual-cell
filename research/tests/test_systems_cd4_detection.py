import numpy as np
import pytest
from scipy.special import ndtr
from scripts import systems_cd4_detection as d


@pytest.mark.parametrize('counts', [[0], [0,0,0,0], [1,2,2,1], [4,0,4,0,5,1]])
def test_pair_enumeration_with_ties(counts):
    rng = np.random.default_rng(928)
    y = np.asarray(counts)
    n = len(y)
    pm = np.stack([rng.random((2,n)),rng.normal(size=(2,n)),rng.uniform(.1,2,(2,n))],axis=2)
    raw,oracle,terms = d.person(pm,y)
    truth = np.array([np.mean(np.sign(k-y))*.5+.5 for k in y])
    for values, expected in [(pm[:,:,0], raw),(np.broadcast_to(y>0,(2,n)).astype(float), oracle)]:
        scores = []
        for seed in range(2):
            p,m,s = values[seed],pm[seed,:,1],pm[seed,:,2]
            def win(i,j):
                q = ndtr((m[i]-m[j])/np.hypot(s[i],s[j]))
                return p[i]*(1-p[j])+.5*(1-p[i])*(1-p[j])+p[i]*p[j]*q
            scores.append([np.mean([win(i,j) for j in range(n)]) for i in range(n)])
        np.testing.assert_allclose(scores,expected,rtol=0.,atol=1.e-14)
    np.testing.assert_allclose(terms['raw'],np.mean((raw.mean(0)-truth)**2),atol=1.e-14)
    np.testing.assert_allclose(terms['oracle'],np.mean((oracle.mean(0)-truth)**2),atol=1.e-14)
    np.testing.assert_allclose(terms['raw'],terms['detection']+terms['order']+terms['cross'],atol=1.e-14)


def test_no_error_when_detection_exact_and_positive_counts_tied():
    y = np.array([0,5,0,5])
    row = np.column_stack([y>0,np.ones(4),np.ones(4)])
    _,_,info = d.person(np.stack([row,row]),y)
    assert all(info[k]==0 for k in ('raw','oracle','detection','order','cross','gain'))


def test_draws_and_omissions_are_paired_ratios_of_means():
    records = [dict(raw=4.,oracle=4.,gain=0.),dict(raw=2.,oracle=0.,gain=2.),
               dict(raw=1.,oracle=1.,gain=0.)]
    table = d.stats(records,0,sizes=[500])
    np.testing.assert_allclose(table['mean']['percent'],200/7)
    np.testing.assert_allclose(table['omissions']['percent'],[200/3,0.,200/6])
    sample = np.random.default_rng([866,0,500]).multinomial(3,[1/3]*3,500)
    delta = (sample@[0.,2.,0.])/(sample@[4.,2.,1.])*100
    np.testing.assert_allclose(table['limits']['500']['percent']['95'],np.quantile(delta,[.025,.975]))


def test_invalid_scale():
    with pytest.raises(ValueError):
        d.person(np.zeros((2,4,3)),np.arange(4))
