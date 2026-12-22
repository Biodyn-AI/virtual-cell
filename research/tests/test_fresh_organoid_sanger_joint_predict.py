import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_sanger_joint_predict import selected_targets, calibrate


def test_target_selection_respects_user_order_and_rejects_unknowns():
    genes=['G1','G2','G3'];np.testing.assert_equal(selected_targets(genes,None),[0,1,2]);np.testing.assert_equal(selected_targets(genes,['G3','G1']),[2,0])
    for targets in (['nope'],['G1','G1'],[]):
        with pytest.raises(ValueError):selected_targets(genes,targets)


def test_saved_historical_calibration_slice_is_gene_keyed():
    model={k:np.array(v) for k,v in {'g_offset':[4.,1.],'g_center_y':[2.,7.],'g_center_x':[0.,3.],'g_slope':[1.,2.]}.items()}
    out=calibrate(model,'g',np.array([[4.]]),np.array([1]));np.testing.assert_equal(out['g_offset'],[[5.]]);np.testing.assert_equal(out['g_affine40'],[[9.]])
