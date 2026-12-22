import numpy as np
import pytest
from scripts import growth1071_replay as check


def test_order_tie_breaks_and_well_isolation():
    q = np.tile(np.arange(16.),(3,1))
    q[:,:9] = [[8,1,6,3,2,7,9,4,0],[8,1,6,3,1,7,9,4,0],[8,1,6,8,1,3,9,4,0]]
    ordered = check.canonical(q)
    np.testing.assert_array_equal(ordered[:,:6],[[8,1,6,3,2,7],[3,1,7,8,1,6],[8,1,3,8,1,6]])
    np.testing.assert_array_equal(ordered[:,6:9],np.tile([0,4,9],(3,1)))
    np.testing.assert_array_equal(ordered[:,9:],q[:,9:])
    design = check.expand(ordered,np.zeros(16),np.ones(16))
    assert design.shape==(3,153)
    np.testing.assert_array_equal(design[:1],check.expand(ordered[:1],np.zeros(16),np.ones(16)))
    np.testing.assert_array_equal(design[0,[0,1,17,18,33,-1]],[1,4,16,4,1,16])


def test_pair_balanced_clipped_response_four_robust_steps():
    x = np.zeros((4,17))
    x[:,0] = 1.
    y = np.array([3.,32.,-1.,-2.])
    w = np.array([2.,2/3,2/3,2/3])
    intercept = 0.
    for _ in range(4):
        target = np.minimum(y,20.)
        v = w if _==0 else w*np.minimum(1.,6/abs(target-intercept))
        intercept = v@target/(50+v.sum())
    coef = check.fit(x,y,np.array(['a','b','b','b']))
    np.testing.assert_allclose(coef,np.r_[intercept,np.zeros(16)],atol=1.e-13)


def test_ten_variants_cover_exact_pair_and_same_day_support_separately():
    start = np.array([[10.,14.,18.]])
    offset = np.array([[0.,2.,6.]])
    counts = np.array([[12,12,30,73,30]])
    corrections = np.array([[4.,-4.]])
    pred,w = check.assemble(start,offset,np.array([3.]),counts,corrections)
    np.testing.assert_allclose(w,[[.5,.75]])
    np.testing.assert_allclose(pred,[[21.,21.,20.,19.,25.,20.,17.,20.,17.,22.]])


def test_swapped_output_labels_rejected_before_accessing_development_wells():
    names = ['no_error1071','equal1071','linear1071','no_neural1071','full1071',
             'reverse1071','no_cal1071','opposite1071','plain1071','profile1071']
    receipt = dict(study=1071,history=check.HISTORY,names=names,lock=check.LOCK)
    check.registry(receipt)
    names[1],names[2] = names[2],names[1]
    with pytest.raises(AssertionError):
        check.registry(receipt)
