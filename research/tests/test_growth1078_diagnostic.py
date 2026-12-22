import numpy as np
from scripts import growth1078_diagnostic as check


def test_decode_growth_uses_center_and_handles_negative_combinations():
    singles = np.array([[111.,120.,100.,20.,50.,50.],[0.,-13.,3.,5.,-20.,6.]])
    offset = np.arcsinh(np.array([[0.,3.,-4.],[1.,2.,3.]])/15.)
    z = check.predict(np.arcsinh((100.-singles)/25.),offset)
    np.testing.assert_allclose(z,[[50.,53.,46.,50.,50.],[-19.,-18.,-17.,-20.,-20.]])


def test_one_missing_omission_blocks_the_joint_conclusion():
    cols = ('point','omissions','lower','both')
    base = dict(gain=.2,negative=0,ci={'0.975':[.01,.5]})
    a = {'A':base,'B':base,'C':dict(base,gain=-.1,negative=3,ci={'0.975':[-1.,1.]})}
    b = {'A':dict(base,negative=1),'B':dict(base,ci={'0.975':[-.1,.2]}),'C':base}
    assert [check.joint([a,b])[k] for k in cols]==[['A','B'],['B'],['A'],[]]


def test_margin_uses_competitor_cost_minus_candidate_cost():
    mae = np.arange(8,dtype=float)[None,:]
    np.testing.assert_allclose(check.gains(mae),[[1.,2.,3.,4.,-1.,-2.]])
