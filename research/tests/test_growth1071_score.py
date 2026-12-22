import numpy as np
from scripts import growth1071_score as score


def test_restore_tangent_to_both_fields_each_draw():
    old = np.array([[3.,5.],[4.,5.],[4.,4.]])
    ref = np.array([3.5,2.,5.])
    controls = np.array([[1.,4.],[4.,4.],[5.,7.]])
    best,win = score.reselect(old-ref[:,None],ref,controls)
    np.testing.assert_array_equal(best,[[1.,1.,3.,3.5,1.],[2.,2.,2.,2.,4.],[4.,4.,4.,4.,5.]])
    np.testing.assert_array_equal(win,[[0,0,-1,-2,0],[-2,-2,-2,-2,0],[-1,-1,-1,-1,0]])


def test_control_mixtures_exclude_nominee_and_history():
    x = np.random.default_rng(1071).normal(size=(20,13))
    names,z = score.prepare(x)
    assert z.shape==(20,49) and len(set(names))==45
    assert names[:9]==score.fit.NAMES[:9]
    np.testing.assert_array_equal(z[:,:9],x[:,:9])
    np.testing.assert_array_equal(z[:,9],x[:,:2].mean(1))
    np.testing.assert_array_equal(z[:,44],x[:,7:9].mean(1))
    np.testing.assert_array_equal(z[:,45:-1],x[:,10:])
    np.testing.assert_array_equal(z[:,-1],x[:,9])
    assert score.FIXED[-3:]==['tangent1063','uniform1057','unshrunk1052']


def test_omission_veto_and_first_three_attribution_controls():
    def site():
        return dict(groups={k:dict(negative=0,ci={'0.975':[.01,.04]},fixed_ci={'0.975':[.01,.04]})
                            for k in ['matched','all']+score.fit.NAMES[:3]})
    for control in score.fit.NAMES[:3]:
        panels = {'FF_date':site(),'FG_date':site()}
        assert score.passed(panels)==(True,True)
        panels['FF_date']['groups'][control]['fixed_ci']['0.975'][0] = 0.
        assert score.passed(panels)==(True,False)
        panels['FG_date']['groups']['matched']['negative'] = 1
        assert score.passed(panels)==(False,False)
