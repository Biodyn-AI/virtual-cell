import json
import numpy as np
from scripts.scale1102 import split_training, eligible, overview


def test_new_line_on_plate_excluded_even_from_old_training():
    rows = np.array([['a','t','0','u','1'],['b','t','0','u','2'],
                     ['c','t','0','u','2'],['d','t','0','u','3'],
                     ['b','v','0','u','1'],['e','v','0','u','2'],
                     ['f','v','0','u','3']])
    panel = np.ones((7,4))
    panel[5,0] = np.nan
    small,large = split_training(rows,panel,'1',4)
    np.testing.assert_equal(small,[2,3])
    np.testing.assert_equal(large,[2,3,6])
    np.testing.assert_equal(eligible(rows,panel,small,'1',0),[0])
    panel[0,2:] = np.nan
    assert len(eligible(rows,panel,small,'1',0))==0


def test_equal_plate_weight_and_control_selection():
    names = ['small_fixed_complete','large_fixed_complete','large_fixed_training_only']
    panels = {'1':np.diag([2.,1.,2.]),'7':np.diag([6.,1.,2.]),'8':np.diag([4.,1.,2.])}
    x = overview(panels,names)
    assert x['all']['primary_gain_pct']==75.
    assert x['other']['primary_gain_pct']==50.
    assert x['improved']==3
    assert x['all']['controls']==11
    assert json.loads(json.dumps(x,allow_nan=False))['improved']==3
