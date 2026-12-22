import numpy as np
import pytest
from repeat_p27_other_cycles import last_profile, gerard_proxies


def test_last_profile_keeps_paired_maps_on_one_clock_and_rejects_drift():
    t=np.arange(501)/10
    y=np.cos(2*np.pi*t/10)+1
    sampled=last_profile(t,[0,100,200,300,400,500],y,{'a':2-y,'b':y/2})
    assert sampled['period']==10 and sampled['last_curve_relative_rmse']<1e-12
    np.testing.assert_equal(sampled['p27'],y[400:500])
    with pytest.raises(ValueError,match='period'):
        last_profile(t,[0,100,200,300,400,470],y,{'a':y})


def test_gerard_counts_every_bound_inhibitor_once():
    names=['Mdp27','Mep27','Map27','Mbp27','p27','p27p','pRBp','pRBpp','pRBc2','Cb','Mb','Mbi']
    cols={k:np.array([j,j+1.]) for j,k in enumerate(names)}
    p27,rb,cycle=gerard_proxies(cols)
    np.testing.assert_equal(p27, [15.,21.])
    np.testing.assert_equal(rb['double'],cols['pRBpp'])
    np.testing.assert_equal(rb['all'],cols['pRBp']+cols['pRBpp']+cols['pRBc2'])
    np.testing.assert_equal(cycle,cols['Cb']+cols['Mb']+cols['Mbi']+cols['Mbp27'])
