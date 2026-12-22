import numpy as np
from scripts import growth1078_score as audit


def test_competition_contains_91_controls_and_restores_previous_nominee():
    p = np.arange(19*10,dtype=float).reshape(10,19)
    names,x = audit.candidates(p[:,:14],p[:,14:])
    assert x.shape==(10,97) and len(set(names))==91
    np.testing.assert_array_equal(x[:,:13],p[:,:13])
    np.testing.assert_array_equal(x[:,13],p[:,:2].mean(1))
    np.testing.assert_array_equal(x[:,90],p[:,11:13].mean(1))
    np.testing.assert_array_equal(x[:,91:-1],p[:,14:])
    np.testing.assert_array_equal(x[:,-1],p[:,13])
    values = np.ones((3,97))
    values[:,91] = [.5,.9,1.3]
    values[:,0] = [.2,2.,2.]
    previous = np.array([[.4,.6],[1.,1.4],[.9,1.1]])
    best = audit.select(values,previous)
    np.testing.assert_allclose(best,[[.2,.2,.4,.5,.2],[.9,.9,.9,.9,1.],[.9,1.,.9,1.1,1.]])


def test_paired_transfer_margin_and_fixed_sign():
    errors = np.tile(np.arange(97,dtype=float),(4,1))
    contrasts = audit.fixed(errors)
    np.testing.assert_array_equal(contrasts[:,0],np.full(4,-96.))
    np.testing.assert_array_equal(contrasts[:,-2:],np.ones((4,2)))
    assert contrasts.shape==(4,20)


def test_both_site_decision_and_pretraining_ablation_required():
    records = {k:{'groups':{name:{'negative':0,'ci':{'0.975':[.01,.22]},'fixed_ci':{'0.975':[.005,.34]}}
                for name in ['all','matched',*audit.FIXED[:3]]}} for k in ('FF_date','FG_date')}
    assert audit.passed(records)==(True,True)
    records['FF_date']['groups']['scratch1078']['fixed_ci']['0.975'][0] = -.01
    assert audit.passed(records)==(True,False)
    records['FG_date']['groups']['matched']['negative'] = 1
    assert audit.passed(records)==(False,False)
