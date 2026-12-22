"""Study 821. Artificial assay fixtures, no target panels or fitted releases."""
import numpy as np
import pytest
import torch

from scripts import systems_redistribution_transfer_controls as bank


def toy(r=3,n=300,q=.1):
    rng = np.random.default_rng(r)
    raw = rng.integers(0,200,size=(n,2,2,r)).astype(float)
    groups = np.arange(n)%4
    axis = np.arange(n)
    x,y = bank.old.history(raw,groups,q)
    reference = rng.normal(size=(n,7)).astype(np.float32)
    return (axis,x,y),raw,groups,reference


def test_roster_and_reference():
    assert bank.SEEDS==(821,1821) and set(bank.SEEDS).isdisjoint(bank.old.model.SEEDS)
    assert bank.METHODS==[
        "atlas_pooled_ridge","atlas_pooled_boost","atlas_pooled_flat",
        "atlas_domain_ridge","atlas_domain_boost","atlas_domain_flat",
        "atlas_source_ridge","atlas_source_boost","atlas_source_flat",
        "atlas_pooled_mean","atlas_domain_mean","atlas_source_mean"]
    assert bank.sha(bank.REPO/bank.PATHS[0])==bank.PLAN
    assert bank.stamp()[bank.PATHS[0]]==bank.PLAN


@pytest.mark.parametrize("r",[2,3,4])
@pytest.mark.parametrize("q",[.1,1.])
def test_same_historical_view_and_scaling_as_818(r,q):
    (axis,x,y),raw,groups,ref = toy(r,80,q)
    table = bank.prepare([(axis,x,y)],ref)
    original = bank.old.model.fit(axis,x,y,(ref[:,:3],ref[:,3:]),seeds=(),epochs=0)
    np.testing.assert_array_equal(original["center"].numpy(),table.center)
    np.testing.assert_array_equal(original["spread"].numpy(),table.spread)
    assert original["scales"][0].item()==table.scale
    for j in range(r):
        pair = raw[:,0,:,j]
        view = bank.old.view(pair,groups,q)
        expected = bank.old.model._smooth_terms(view)
        assay = np.clip((expected-table.center)/table.spread,-5.,5.).astype(np.float32)
        indices = np.arange(len(axis))*r+j
        np.testing.assert_array_equal(table.rows(indices),np.column_stack((assay,ref)))
        np.testing.assert_array_equal(table.y[indices],np.clip(y[:,j,0]/table.scale,-25.,25.))
        altered = raw.copy()
        altered[:,:,:,j] += 90
        np.testing.assert_allclose(bank.old.history(altered,groups,q)[1][:,j,0],y[:,j,0],atol=1.e-14)
    np.testing.assert_array_equal(bank.typical([(axis,x,y)],len(axis))[0],np.median(x[:,:,:2],1))


def test_streaming_ridge_and_balanced_gene_weights():
    panels = [toy(r,120)[0] for r in (2,3,4)]
    table = bank.prepare(panels,toy(2,120)[3])
    np.testing.assert_allclose(np.bincount(table.gene,weights=table.w),np.full(120,9.))
    assert np.isclose(table.w.mean(),1.)
    x = table.rows(np.arange(len(table.y))).astype(np.float64)
    x = np.column_stack((np.ones(len(x)),x))
    gram = x.T@(x*table.w[:,None])
    gram[1:,1:] += np.eye(x.shape[1]-1)*.03*len(x)
    naive = np.linalg.solve(gram,x.T@(table.w*table.y))
    np.testing.assert_allclose(bank.ridge(table,batch=45),naive,rtol=0.,atol=1.e-11)


@pytest.mark.parametrize("n,k",[(8,1),(100000,1),(100001,2),(300010,4)])
def test_shards_use_every_observation_once(n,k):
    blocks = bank.shards(n)
    assert len(blocks)==k and max(map(len,blocks))<=100000
    np.testing.assert_array_equal(np.sort(np.concatenate(blocks)),np.arange(n))
    np.testing.assert_array_equal(np.concatenate(blocks),np.concatenate(bank.shards(n)))


def test_combination_and_domain_mapping():
    assert bank.DOMAIN=={"state":(0,1),"drug":(4,5)}
    source = np.stack([np.full((3,7),j+1.) for j in range(6)])
    x = np.zeros((7,6))
    typical = np.array([np.full((7,2),j/8.) for j in range(6)])
    typical[1,2] = np.nan
    sim = .25+.75*np.exp(-np.nan_to_num(np.abs(typical).mean(2),nan=np.inf))
    target = np.arange(21).reshape(3,7)
    for task in bank.DOMAIN:
        weights = bank.old.model.weights(sim,task,1)[0]
        forecast = bank.combine(target,target*2,source,typical,x,task)
        np.testing.assert_array_equal(forecast[:3],target)
        np.testing.assert_array_equal(forecast[3:6],target*2)
        np.testing.assert_array_equal(forecast[6:9],np.sum(source*weights[:,None],axis=0))
        for j in range(3):
            np.testing.assert_array_equal(forecast[j+9],forecast[3*j:3*j+3].mean(axis=0))


def test_regressions_and_single_control_isolation():
    bank.configure()
    panel,raw,groups,ref = toy()
    table = bank.prepare([panel],ref)
    model = bank.fit(table,epochs=1,rounds=3)
    q = .1
    view = bank.old.view(raw[:,0,:,0],groups,q)
    expected = model.predict(view,ref)
    assert expected.shape==(3,len(ref)) and np.isfinite(expected).all()
    assert len(model.flat)==2 and len(model.trees)==1
    assert all(v.hidden[0].in_features==49 for v in model.flat)
    assert model.trees[0][1].num_features()==49
    changed = model.predict(bank.old.view(raw[:,0,:,1],groups,q),ref)
    np.testing.assert_array_equal(model.predict(view,ref),expected)
    assert np.any(changed!=expected)
    with pytest.raises(ValueError):
        model.predict(view[:,:,None],ref)
    # Recreate the 818 architecture explicitly, without using any fitted 818 network.
    torch.manual_seed(821)
    assert isinstance(model.flat[0],bank.old.model.Response)


def test_single_pair_schema_and_round_trip(tmp_path):
    n = 10000
    axis = np.arange(n)
    chromosome = np.tile([str(k+1) for k in range(20)],500)
    groups = bank.old.split.split_axis(chromosome)
    packet = dict(common=axis,chromosome=chromosome,groups=groups,pair=np.ones((n,2)))
    source = tmp_path/"fake.npz"
    np.savez(source,**packet)
    v = bank.old.load_pair(source,bank.sha(source),chromosome)
    np.testing.assert_array_equal(v[2],packet["pair"])
    np.savez(source,**packet,forbidden=np.ones(n))
    with pytest.raises(ValueError):
        bank.old.load_pair(source,bank.sha(source),chromosome)
    path = tmp_path/"a"
    value = np.zeros((12,n,2))
    digest = bank.save(path,axis,chromosome,groups,value)
    assert digest==bank.sha(path/"forecasts.npz")
    with np.load(path/"forecasts.npz",allow_pickle=False) as f:
        assert set(f)=={"labels","common","chromosome","groups","predictions"}
        np.testing.assert_array_equal(f["labels"],bank.METHODS)
        np.testing.assert_array_equal(f["predictions"],value)
    with pytest.raises((ValueError,FileExistsError)):
        bank.save(path,axis,chromosome,groups,value)
    with pytest.raises(ValueError):
        bank.save(tmp_path/"b",axis,chromosome,groups,value*np.nan)


def test_approval_and_pins_before_source_or_control_access(monkeypatch,tmp_path):
    def blocked(*args):
        pytest.fail("Unexpected data access before preflight")
    monkeypatch.setattr(bank.old,"source",blocked)
    monkeypatch.setattr(bank.old,"inputs",blocked)
    monkeypatch.setattr(bank.old,"reference",blocked)
    monkeypatch.setattr(bank,"ROOT",tmp_path)
    (tmp_path/"frozen.sha256").write_text("unregistered")
    with pytest.raises(ValueError):
        bank.release(bank.old.PINS,"0"*64)
    with pytest.raises(ValueError):
        bank.release(bank.old.PINS,"0"*64,authorized=True)
    with pytest.raises(ValueError):
        bank.release({"state":"9"*64},"0"*64,authorized=True)


def test_reference_cache_refuses_unmatched_bytes(tmp_path,monkeypatch):
    monkeypatch.setattr(bank,"ROOT",tmp_path)
    np.savez(tmp_path/"reference.npz",features=np.zeros((10,12)))
    with pytest.raises(ValueError):
        bank.cached_reference()
