import numpy as np
from scripts import growth1063_score as score


def test_reselection_retains_reference_and_compares_new_controls():
    old = np.array([[3.,5.],[4.,5.],[4.,4.]])
    ref = np.array([3.5,2.,5.])
    controls = np.array([[1.,4.],[4.,4.],[5.,7.]])
    best,win = score.reselect(old-ref[:,None],ref,controls)
    np.testing.assert_array_equal(best,[[1.,1.,3.,3.5,1.],[2.,2.,2.,2.,4.],[4.,4.,4.,4.,5.]])
    assert win.shape==best.shape


def test_mixing_only_controls_and_fixed_comparisons():
    rng = np.random.default_rng(59)
    x = rng.normal(size=(10,13))
    names,z = score.prepare(x)
    assert z.shape==(10,49) and len(names)==45
    np.testing.assert_array_equal(z[:,:9],x[:,:9])
    np.testing.assert_array_equal(z[:,9],x[:,:2].mean(1))
    np.testing.assert_array_equal(z[:,44],x[:,7:9].mean(1))
    np.testing.assert_array_equal(z[:,45:-1],x[:,10:])
    np.testing.assert_array_equal(z[:,-1],x[:,9])


def test_negative_omission_vetoes_success_and_fixed_controls_determine_attribution():
    def site():
        return dict(groups={k:dict(negative=0,ci={'0.975':[.01,.04]},fixed_ci={'0.975':[.01,.04]})
                            for k in ('matched','all','unshrunk1052','uniform1063','nonlinear1063')})
    panels = {'FF_date':site(),'FG_date':site()}
    assert score.passed(panels)==(True,True)
    panels['FF_date']['groups']['nonlinear1063']['fixed_ci']['0.975'][0] = 0.
    assert score.passed(panels)==(True,False)
    panels['FG_date']['groups']['matched']['negative'] = 1
    assert score.passed(panels)==(False,False)
