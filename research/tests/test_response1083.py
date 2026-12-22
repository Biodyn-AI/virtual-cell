import numpy as np
from scripts.response1083 import split, reliability, aggregate


def test_blocked_and_count():
    labels=np.array([['a','x','1','u','a'],['a','x','2','u','b'],
                     ['b','x','2','u','c'],['c','x','1','u','b']])
    train,query,exact=split(labels,'a')
    np.testing.assert_equal(train,[2,3])
    np.testing.assert_equal(query,[0])
    np.testing.assert_equal(exact,[False])


def test_agreement_and_negative():
    x=np.array([[1.,-1],[1.,-1],[-1.,1],[-1.,1]])
    assert reliability(x,np.array(['x','x','y','y']),np.array([0,1,0,1]))>0.99
    assert reliability(x,np.array(['x','y','x','y']),np.array([0,0,1,1]))==0
    assert reliability(x,np.array(['x','x','y','y']),np.zeros(4))==0


def test_equal_plate_weight():
    assert aggregate([{'mse':1.,'top1':None},{'mse':2.,'top1':.3}])==dict(mse=1.5,top1=.3)
