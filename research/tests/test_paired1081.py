import numpy as np
import pytest
from scripts.paired1081 import ranks,check_pair,fit


def test_ties_and_constant_columns():
    np.testing.assert_allclose(ranks(np.array([[0,1],[0,1],[3,1],[6,1]])),
                               [[.25,.5],[.25,.5],[.625,.5],[.875,.5]])


def test_alignment_required():
    ids=np.array(['a','b'])
    check_pair(ids,ids)
    with pytest.raises(ValueError):
        check_pair(ids,ids[::-1])
    with pytest.raises(ValueError):
        check_pair(ids[:1].repeat(2),ids[:1].repeat(2))


def test_feature_only_forecasts_are_bounded_and_permute_with_queries():
    rng=np.random.default_rng(1081)
    x=rng.random((120,9))
    q=rng.random((8,9))
    a=fit(x,x[:,0],q)
    b=fit(x,x[:,0],q[::-1])
    for key,value in a.items():
        assert value.min()>=0 and value.max()<=1
        np.testing.assert_allclose(value,b[key][::-1],atol=1.e-6)
