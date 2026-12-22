import numpy as np
import torch

from scripts import systems_protein_recalibration_profiles as m


def test_masked_labels_do_not_enter_network():
    torch.manual_seed(320)
    z = torch.randn(3,128,25)
    y = torch.rand(3,128,6)
    net = m.net.Network('balanced')
    original = m.mask(z,y,[net])
    changed = y.clone()
    changed[:,:32] = 100.
    alternate = m.mask(z,changed,[net])
    for a,b in zip(original,alternate,strict=True):
        np.testing.assert_array_equal(a[:,:32],b[:,:32])
        assert np.max(abs(a[:,32:]-b[:,32:]))>1.e-6
    r,q = original
    assert q.shape==(3,128,6,7)
    np.testing.assert_allclose(r.reshape(3,4,32,6).mean(2),.5,atol=2.e-12)


def test_ties_and_pair_score():
    y = np.tile(np.arange(32)//2,(3,6,4)).transpose(0,2,1)
    r = np.full(y.shape,.5)
    u = r-.25
    q = np.broadcast_to(np.arange(1,8)/8,(*y.shape,7)).copy()
    q[...,0] = 1/32
    scores = m.scores(y,r,u,q)
    assert scores.shape==(3,128,6,16)
    np.testing.assert_allclose(scores[:,0,:,0],.5-1/8)
    np.testing.assert_allclose(scores[:,0,:,7],((1/32-.25)**2-(1/32-.5)**2)/.02)
    np.testing.assert_allclose(scores[:,0,:,8],1/32-.5)


def test_self_and_peers_are_disjoint_normal_equations():
    rng = np.random.default_rng(16)
    state = rng.normal(size=(4,128,6,11))
    score = rng.normal(size=(4,128,6,16))
    own,peers = m.solve(state,score)
    for i in range(len(state)):
        for mask,solution in [(np.arange(4)==i,own[i]),(np.arange(4)!=i,peers[i])]:
            for j in range(6):
                a = state[mask,:,j].reshape(-1,11)
                b = score[mask,:,j].reshape(-1,16)
                fit = np.linalg.solve(a.T@a/len(a)+np.eye(11)*.2,a.T@b/len(a))
                np.testing.assert_allclose(fit,solution[j],atol=1.e-12)
