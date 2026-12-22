import numpy as np
from scripts import growth1087_verify as replay


def test_reselection_restores_nominee_across_all_fields():
    x = np.full((2,61),10.)
    x[:,0] = [3.,7.]
    x[:,45] = [4.,6.]
    x[:,54] = [5.,5.]
    x[:,55] = [4.,4.]
    x[:,56] = [2.,8.]
    x[:,57] = [3.,5.]
    old = np.array([[6.,7.],[6.,7.]])
    fields,new = replay.reselect(x,old)
    np.testing.assert_array_equal(fields,[[3.,3.,4.,5.,5.,3.],[7.,6.,6.,5.,5.,4.]])
    np.testing.assert_array_equal(new,[[2.,2.,2.,2.,2.,2.],[7.,6.,4.,5.,5.,4.]])


def test_same_cost_is_not_a_pass():
    row = dict(gain=.1,worst_deletion=0.,negative=1,ci={'0.95':[.1,.1],'0.975':[.1,.1],'0.99375':[.1,.1]})
    replay.check(row,np.array([.1,.2,0.,.1,.1]),3)
