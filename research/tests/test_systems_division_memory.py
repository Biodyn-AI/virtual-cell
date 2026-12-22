"""977. Test causal histories and forward training boundaries."""
import numpy as np
import torch
from scripts import systems_division_memory as network


def test_history_invariance_and_recent_cut():
    rng = np.random.default_rng(576)
    seq = rng.normal(0,.2,(5,17,4))
    mask = np.arange(17)[None,:]<np.array([17,11,8,7,5])[:,None]
    before = network.channels(seq,mask)
    changed = seq.copy()
    changed[~mask] = 100
    changed[:,:,2:] = changed[:,:,2:]@np.array([[0,1],[-1,0]])+5
    np.testing.assert_allclose(before,network.channels(changed,mask),rtol=0.,atol=2.e-6)
    assert np.all(before[:,:,6]==mask[:,1:][:,::-1])
    assert not np.any(before[before[:,:,6]==0])
    changed[:,5:] = rng.normal(0,5,changed[:,5:].shape)
    recent = network.transform(torch.tensor(before),'recent')
    np.testing.assert_array_equal(recent,network.transform(torch.tensor(network.channels(changed,mask)),'recent'))
    assert torch.all(recent[:,:12]==0)
    assert torch.all(recent[:,12,3]==0)
    pooled = network.transform(torch.tensor(before),'pooled').numpy()
    np.testing.assert_allclose(pooled.sum(1),before.sum(1),atol=4.e-6)
    assert np.all(pooled[before[:,:,6]==0]==0)


def test_lag_and_blocks():
    clocks = np.arange(2,72,2)
    for cutoff,stop in [(24,36),(36,48),(48,72)]:
        fit,issue = network.windows(clocks,cutoff)
        assert clocks[fit].max()+2==cutoff and clocks[fit].min()==2
        np.testing.assert_array_equal(clocks[issue],np.arange(cutoff,stop,2))
    np.testing.assert_equal(network.labels(np.arange(-1,9),4),[1,0,2,2,3,3,4,4,5,5])
    np.testing.assert_equal(network.labels(np.arange(-1,5),2),[1,0,2,3,4,5])


def test_batch_shapes_and_determinism():
    groups = [np.arange(100),np.arange(100,500),np.arange(500,600)]
    batch = network.batches(groups,1977,100)
    np.testing.assert_equal(batch,network.batches(groups,1977,100))
    assert batch.shape==(100,384)
    assert abs(np.mean((batch>=100)&(batch<500))-.5)<.012
    torch.manual_seed(1977)
    model = network.Memory()
    scores = model(torch.zeros((4,16,7)),torch.zeros((4,7)))
    assert scores.shape==(4,6)
    torch.testing.assert_close(scores[0],scores[2])
