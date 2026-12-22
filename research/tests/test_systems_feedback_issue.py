import numpy as np
from scripts.systems_feedback_issue import variant
from test_systems_feedback import example


def test_small_driver_scales_log_ratios_only_and_preserves_input():
    ev = example()
    trace = np.array([[0,0.,0.],[1,1.,1.],[40,1.,1.]])
    drivers = {'tight':trace, 'standard':trace*[[1,.5,.5]]}
    for mode,s in [('tiny8',1.e-8), ('tiny12',1.e-12), ('standard',.5)]:
        net,_,pred = variant(ev,[0,40],drivers,mode)
        assert pred['activity'][-1, net.clamps[0]] == np.tanh(.5*s)
        assert 0 < np.abs(pred['protein']).max() < s
    assert trace[1,1] == 1.


def test_shuffles_and_control_reuse_same_masking_rules():
    trace = np.array([[0,1.,0.],[40,1.,0.]])
    for name in ['no_erk','zero','shuffle_targets','shuffle_signals','global_cap','half_step']:
        _,info,pred = variant(example(),[0,40],{'tight':trace},name)
        assert info['signals']['max_after']<=.5500000001
        if name in ['no_erk','zero']:
            assert not pred['rna'].any()
