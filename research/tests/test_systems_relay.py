"""Forward simulation must not count imposed signals as new dynamic states."""
import numpy as np
import pytest

from test_systems_site_cell import small, MINUTES, DRIVE
from vhcell.systems_site_cell import integrate
from vhcell.systems_relay import project, sample, reroute, propagate


def test_sign_support_and_conflict():
    graph = dict(nodes=np.arange(5), substrate_node=np.array([0,2,2,2,2,-1,3]),
                 site_activity=np.array([1,-1,1,-1,1,1,0]),
                 site_conflict=np.array([0,0,0,1,0,0,0],bool))
    activity = np.array([[0]*5,[1,0,3,-2,0]])
    residual = np.array([[0]*7,[7,9,3,7,9,1,1]])
    use = np.array([1,1,1,1,0,1,1],bool)
    ids, values, n = project(graph,np.array([0]),use,activity,residual)
    assert n==2
    np.testing.assert_array_equal(ids,[2,3,2])
    np.testing.assert_array_equal(values,[[0]*3,[3,-2,-3]])
    with pytest.raises(ValueError):
        project(graph,np.array([0]),use,activity,residual[:,1:])


def test_late_decay_after_last_sample():
    expected = [[0,0],[1,-1],[2,-2],[1,-1],[.5,-.5]]
    np.testing.assert_allclose(sample([0,15],np.array([[0,0],[2.,-2.]]),[0,7.5,15,45,75],30),expected)


def test_support_stays_joint_in_shuffle():
    ids = np.array([1,2,3,4,5,6,3,4,5,6,7,8,9])
    shuffled = reroute(ids,6)
    assert set(ids[:6])==set(shuffled[:6])
    assert set(ids[6:])==set(shuffled[6:])
    np.testing.assert_array_equal(shuffled[2:6],shuffled[6:10])
    np.testing.assert_array_equal(shuffled,reroute(ids,6))
    assert np.any(shuffled!=ids)


def test_zero_addition_exact_replay_and_late_activity():
    model = small()
    src = DRIVE[:,1:2].copy()
    baseline = integrate(*model,DRIVE,MINUTES)
    ids = np.array([4,4])
    def simulate(mode):
        return propagate(model,DRIVE,MINUTES,ids,np.hstack([src,src]),1,mode)
    for k,v in simulate('replay').items():
        np.testing.assert_allclose(v,baseline[k],atol=1.e-12)
    full = simulate('relay')
    assert full['activity'][1,4]>baseline['activity'][1,4]
    assert full['rna'][3,5]>baseline['rna'][3,5]
    assert full['protein'][3,5]>baseline['protein'][3,5]
    np.testing.assert_array_equal(full['activity'][:,:4],baseline['activity'][:,:4])
    for mode in ['flip_enzyme','flip_site']:
        np.testing.assert_allclose(simulate(mode)['activity'],baseline['activity'],atol=1.e-12)
    assert abs(simulate('zero')['protein']).max()<1.e-12
    assert model[2].n==len(model[0].nodes)
