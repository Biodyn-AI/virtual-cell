from pathlib import Path
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_both_sites_of_a_well_are_excluded_from_training():
    from rb_cdk2_landmark import well, split_well
    fields=["cellinfo_1_12_1","cellinfo_1_12_2","cellinfo_2_12_1","cellinfo_2_12_2"]
    train,test=split_well(np.array(fields),"1")
    assert list(train)==[False,False,True,True]
    assert list(test)==[True,True,False,False]
    with pytest.raises(ValueError):
        well("cellinfo_1_12")


def test_signal_scale_uses_training_rows_only():
    from rb_cdk2_landmark import scaled
    x=np.array([1.,3.,13.,103.])
    a,scale=scaled(x,[True,True,False,False])
    assert scale==pytest.approx([2.,1.])
    assert a.tolist()==pytest.approx([-1.,1.,11.,101.])


def test_state_readout_is_continuous_bounded_and_respects_age():
    from rb_cdk2_state import matrices
    ages=np.array([6,6,6,18,18]); levels=np.array([1.,3.,300.,1.,1.])
    x=matrices(ages,np.zeros(5),levels,np.zeros(5))
    assert np.array_equal(x["age_state"][1],x["age_state"][2])
    assert np.array_equal(x["state_only"][0],x["state_only"][3])
    assert not np.array_equal(x["age_interaction"][0],x["age_interaction"][3])


def test_unknown_input_and_invalid_landmark_fail():
    from rb_cdk2_state import matrices
    for age,level in [(10,1.),(18,float("nan"))]:
        with pytest.raises(ValueError):
            matrices(np.array([age]),np.ones(1),np.array([level]),np.zeros(1))
