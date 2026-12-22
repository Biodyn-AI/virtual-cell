import numpy as np
from scripts.score1086 import design, nested


def test_pooled_direction_and_no_query_expression():
    records=np.array([['a','x','1','u','1'],['b','x','2','u','2'],['c','y','1','u','3']])
    x=np.array([[1.,2],[3,4],[5,6]])
    target=np.array([['d','x','1','u','4']])
    predictors=design(x,records,target)
    np.testing.assert_allclose(predictors[0,:,0],x.mean(0))
    np.testing.assert_allclose(predictors[0,:,2],[2.,3.])


def test_no_holdout_in_nested_fit():
    records=np.array([[str(i),'x',str(i%2+1),'u',str(i)] for i in range(10)])
    x=np.random.default_rng(42).normal(size=(9,5))
    a=nested(x,records[:9],records[9:])
    b=nested(x[::-1],records[:9][::-1],records[9:])
    np.testing.assert_allclose(a,b,atol=1.e-9)
