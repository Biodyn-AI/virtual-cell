import numpy as np
import pandas as pd
import pytest

from scripts.repeat_nci_normalization import ARMS, design, estimate, match, transform


def example():
    return pd.DataFrame([
        ('E','L','A','a',1,2,3,'P',100,110,120,0,10,20,3,0),
        ('E','L','C','a',1,2,3,'P',120,120,120,20,20,20,3,0),
        ('E','L','A','a',1,2,3,'P',100,110,120,0,10,20,3,0),
        ('E','L','B','a',1,2,3,'Q',80,70,60,-20,-30,-40,3,0),
        ('E','L','D','a',1,2,3,'Q',90,90,90,-10,-10,-10,3,0),
        ('E','L','B','other',1,2,3,'Q',0,0,0,-100,-100,-100,3,0)],
        columns='experiment line drug lot low middle high plate x0 x1 x2 u0 u1 u2 n d'.split()
    ).assign(unit='M')


def test_direct_physical_plate_matches_disjoint_exposures_and_reuse():
    rows = example()
    mono = rows.drop_duplicates().rename(columns={'middle':'a','drug':'first','lot':'lot1',
                                                 'unit':'au','x1':'growth'})
    raw = rows.drop(columns='plate')
    np.testing.assert_array_equal(match(raw,mono),rows.plate)
    with pytest.raises(ValueError):
        match(raw,mono.iloc[1:])
    with pytest.raises(ValueError):
        match(raw,pd.concat((mono,mono.iloc[:1])))
    with pytest.raises(ValueError):
        match(raw,mono.assign(growth=0.))


def test_exclude_both_drugs_all_lots_and_count_each_remaining_curve_once():
    rows = example()
    target = np.array(['P','Q','R'])
    outputs = design(rows,target)
    assert list(outputs)==list(ARMS)
    x = outputs[ARMS[-1]]
    # C and D have unitless weights .5 each. The two B lots do not contribute.
    plate_p = (10+2*(-5/2.5))/2.5
    plate_q = (-5+2*(10/2.5))/2.5
    np.testing.assert_allclose(x[0,[0,1,3,4,6,7,8,9]],
                               [plate_p,.5,plate_q,.5,5/3,1,plate_p,.5])
    np.testing.assert_allclose(x[2,8:10],[5/3,0.])
    # For C+D, count A once, and both B schedules at their own lot.
    np.testing.assert_allclose(x[1,7],1.5)
    np.testing.assert_allclose(x[1,6],(.5*10-.5*30-.5*60)/3.5)
    alt = rows.copy()
    alt.loc[2,'x0'] += 1
    with pytest.raises(ValueError):
        design(alt,target)


def test_multiplication_corrects_positive_values_and_leaves_losses_unscaled():
    inputs = np.array([[110.,55.],[-20.,99.],[100.,100.]])
    beta = np.array([[10.,10.],[10.,10.],[0.,0.]])
    plate = np.array([20.,20.,0.])
    delta,joint = transform(inputs,beta,plate,False)
    np.testing.assert_allclose(delta,[[-10,-5],[0,-9],[0,0]],atol=1.e-10)
    np.testing.assert_allclose(joint,[[5,5,11],[0,0,0],[0,0,0]],atol=1.e-10)
    delta,joint = transform(inputs,beta,plate,True)
    np.testing.assert_allclose(delta,-beta)
    np.testing.assert_allclose(joint[1],[10,10,20])


def test_run_only_missing_history_ties_and_reversal():
    rows = example()
    target = np.array(['P','Q','R'])
    no_history = design(rows.assign(n=0),target)
    assert all(v.shape==(3,13) and np.all(v==0) for v in no_history.values())
    original = design(rows,target)
    swapped = design(pd.concat((rows.iloc[3:],rows.iloc[:3]),ignore_index=True),target)
    for k in ARMS:
        if k!='norm_random':
            np.testing.assert_allclose(original[k],swapped[k],atol=1.e-12)
    run = original['norm_experiment']
    for i in [0,3,8]:
        np.testing.assert_allclose(run[:,i:i+2],run[:,6:8])
    assert np.all(original['norm_none']==0)
    assert np.all(original['norm_estimates'][:,[2,5,10,11,12]]==0)
    equal = rows.copy()
    equal.loc[[0,2],'x1'] = 70
    tied = design(equal,target)[ARMS[-1]][0]
    np.testing.assert_allclose(tied[:3],tied[3:6])


def test_plate_rule_shrinks_toward_other_plates_only():
    total = np.array([[5.,1.],[0.,0.]])
    part = np.array([[10.,.5],[0.,0.]])
    np.testing.assert_allclose(estimate(total,part),[(10-4)/2.5,0.])
    with pytest.raises(ValueError):
        estimate(part,total)


def test_canonicalize_features_before_tree_fitting():
    # A fraction with a repeating decimal and zero changes must have one representation.
    for block in design(example(),np.array(['P','Q','R'])).values():
        assert np.array_equal(block,np.round(block,8))
        assert not np.signbit(block[block==0.]).any()
