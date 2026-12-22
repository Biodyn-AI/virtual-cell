import numpy as np
from scripts import systems_division_paths as model
from scripts import systems_division_paths_verify as check


def test_rebuild_ignores_padding_and_preserves_every_design():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(23,30)).astype(np.float32)
    seq = rng.normal(size=(23,17,4)).astype(np.float32)
    mask = np.arange(17)[None,:]<=rng.integers(4,17,size=(23,1))
    for site in model.b.SITES:
        features = model.features(x,site,dict(seq=seq,mask=mask))
        for mode,replay in check.designs(x,seq,mask,site).items():
            np.testing.assert_allclose(replay,features[:,model.column_ids(mode)],rtol=1.e-6,atol=1.e-6)


def test_timing_losses_decompose_total():
    truth = np.array([0,2,-1,5,0])
    f = np.array([0,0,1,1,1])
    p,q = np.arange(5)/5,np.arange(5)[::-1]/5
    totals = check.by_outcome(f,truth,2,p,q)
    assert totals.shape==(2,4)
    for i in [0,1]:
        t = f==i
        diff = ((q[t]-(truth[t]>0))**2-(p[t]-(truth[t]>0))**2).mean()
        np.testing.assert_allclose(totals[i].sum(),diff,atol=1.e-12)


def test_replay_preserves_training_precision_near_a_tree_cut():
    # The order terms can cancel at zero. Explicit summation must agree
    # mathematically, while the actual forecast needs the original operation order.
    rng = np.random.default_rng(128)
    seq = rng.normal(size=(130,17,4)).astype('f')
    seq[:,:,0] = rng.integers(0,2,size=(130,17))
    mask = np.ones((130,17),bool)
    x = rng.normal(size=(130,30)).astype('f')
    raw = model.features(x,'Granada',dict(seq=seq,mask=mask))
    for k,design in check.designs(x,seq,mask,'Granada',training_precision=True).items():
        np.testing.assert_array_equal(design,raw[:,model.column_ids(k)])
