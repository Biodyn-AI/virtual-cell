import numpy as np
import pytest
from scripts.conditional1090 import experts,folds,load_query


def test_nested_no_plate_or_line_overlap():
    labels=np.array([[str(i%11),'a','1','u',str(i%7)] for i in range(17)])
    seen=[]
    for tr,q in folds(labels):
        for j in [0,4]:
            assert set(labels[tr,j]).isdisjoint(labels[q,j])
        seen.extend(q.tolist())
    assert sorted(seen)==list(range(17))


def test_prediction_without_roster():
    rng=np.random.default_rng(42)
    a,b,q=rng.normal(size=(45,7)),rng.normal(size=(45,6)),rng.normal(size=(4,7))
    full=experts(a,b,q)
    alone=experts(a,b,q[1:2])
    np.testing.assert_allclose(full[1],alone[0],atol=1.e-10)


def test_required_gene_identity():
    columns=np.array(['a','b','c'])
    np.testing.assert_equal(load_query(columns,{'b':2,'c':3,'a':1}),[[1,2,3]])
    for query in [{'a':1},{'b':2,'c':np.nan,'a':1},{'a':1,'b':2,'c':3,'d':0}]:
        with pytest.raises(ValueError):
            load_query(columns,query)
