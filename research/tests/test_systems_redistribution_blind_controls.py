"""Study 817. Artificial counts only, including all simulated 816 packets."""
import json

import numpy as np
import pytest

from scripts import systems_redistribution_blind_controls as bank


def test_frozen_order_and_zero():
    assert len(set(bank.METHODS))==len(bank.METHODS)==149
    assert bank.METHODS[1]=="688.zero"
    assert bank.METHODS[115:125]==["observed."+k for k in [
        "serum_Trento","serum_Karolinska","oxygen_Barcelona","oxygen_Karolinska",
        "drug_Colorado","drug_Karolinska","all_mean","all_median","domain_mean","domain_median"]]
    assert bank.METHODS[125]=="profile_average.serum_Trento"
    assert bank.METHODS[144]=="four_adjustment.domain_median"
    assert bank.METHODS[145:]==["pooled_ridge","pooled_boost","domain_ridge","domain_boost"]
    assert bank.stamp()[bank.CODE[0]]==bank.PLAN


@pytest.mark.parametrize("q",[.1,1.])
def test_control_transform_uses_other_chromosome_groups_only(q):
    pair = 1.+np.arange(48).reshape(24,2)
    pair[0,0] = 0.
    groups = np.tile(np.arange(4),6)
    x = bank.control(pair,groups,q)
    assert x.shape==(24,11)
    scale = np.median(pair[groups!=0],axis=0)
    expected = np.log2(1+pair[0]/(q*scale))-np.log2(1+1/q)
    np.testing.assert_allclose(x[0,:2],expected)
    assert x[0,2]==x[0,0]-x[0,1]
    altered = pair.copy()
    altered[4::4] *= 10000.
    np.testing.assert_array_equal(bank.control(altered,groups,q)[0],x[0])
    for incompatible in [pair[:,:,None],np.stack([pair,pair]),pair[:,:1],pair*0.,-pair,pair*np.nan]:
        with pytest.raises(ValueError):
            bank.control(incompatible,groups,q)


@pytest.mark.parametrize("rotations",[2,3,4])
@pytest.mark.parametrize("q",[.1,1.])
def test_historical_target_excludes_current_index(rotations,q):
    rng = np.random.default_rng(16)
    groups = np.tile(np.arange(4),10)
    raw = rng.integers(1,100,size=(40,2,2,rotations)).astype(float)
    expected = np.empty((len(raw),rotations))
    for j in range(len(raw)):
        median = np.median(raw[groups!=groups[j]],axis=0)
        levels = np.log2(1+raw[j]/(q*median))
        delta = levels[1,1]-levels[0,1]-levels[1,0]+levels[0,0]
        for k in range(rotations):
            expected[j,k] = np.mean(np.delete(delta,k))
    y = bank.historical.targets(raw,groups,q)
    np.testing.assert_allclose(y,expected,rtol=0.,atol=2.e-15)
    raw[:,:,:,1] *= np.arange(1,41)[:,None,None]
    np.testing.assert_array_equal(bank.historical.targets(raw,groups,q)[:,1],y[:,1])


def test_transfers_exclude_missing_and_respect_domain():
    # Family x experiment x gene. No matching source for gene 2.
    prior = np.zeros((3,6,3))
    prior[:,:,0] = np.array([3,5,7,9,13,35])
    prior[:,:,1] = np.array([np.nan,2,8,np.nan,np.nan,11])
    prior[:,:,2] = np.nan
    direct,x = bank.transfers(prior,"drug")
    assert direct.shape==(30,3)
    np.testing.assert_array_equal(direct[:6,0],prior[0,:,0])
    np.testing.assert_array_equal(direct[8:10,0],[24,24])
    np.testing.assert_array_equal(direct[:6,1],[0,2,8,0,0,11])
    np.testing.assert_array_equal(direct[6:10,1],[7,8,11,11])
    assert (direct[:,2]==0.).all() and (x[2]==0.).all()
    np.testing.assert_array_equal(bank.transfers(prior,"serum")[0][8:10,0],[4,4])
    for j,key in enumerate(bank.SOURCES):
        domain = key.split("_")[0]
        _,a = bank.transfers(prior,domain,exclude=j)
        prior[:,j,:] = 1.e9
        _,b = bank.transfers(prior,domain,exclude=j)
        np.testing.assert_array_equal(a,b)


@pytest.fixture
def toy():
    rng = np.random.default_rng(817)
    chrom = np.repeat([str(k+1) for k in range(20)],12)
    indices = np.arange(len(chrom))
    annotations = rng.normal(size=(len(chrom),4))
    external = rng.normal(size=(115,len(chrom)))
    external[1] = 0.
    ref = bank.Reference(chrom,annotations,external)
    panels = []
    for j,r in enumerate([2,4,3,4,3,3]):
        axis = np.delete(indices,[j,50+j])
        groups = bank.split.split_axis(chrom[axis])
        x = rng.integers(0,20,size=(len(axis),2,r)).astype(float)
        y = rng.normal(size=(len(axis),r))
        panels.append(bank.Source(axis,groups,x,y,y+.2,y-.1))
    return ref,panels


def test_equal_source_weights_and_separation(toy):
    ref,panels = toy
    prior = bank.align(panels,len(ref.chromosome))
    assert prior.shape==(3,6,len(ref.chromosome))
    assert np.isnan(prior[:,1,1]).all()
    features,y,weights,ids = bank.training(ref,panels,prior,.1)
    assert all(np.isfinite(v).all() for v in (features,y,weights))
    np.testing.assert_allclose([weights[ids==j].sum() for j in range(6)],np.full(6,len(y)/6))
    original = features[ids==2].copy()
    panels[2].observed[:] = 1.e6
    changed = bank.training(ref,panels,bank.align(panels,len(ref.chromosome)),.1)[0]
    np.testing.assert_array_equal(original,changed[ids==2])


def test_control_only_forecasts_are_independent_of_call_order(toy):
    ref,panels = toy
    trained = bank.fit(ref,panels,.1,"drug")
    axis = np.arange(len(ref.chromosome))
    groups = bank.split.split_axis(ref.chromosome)
    rng = np.random.default_rng(10)
    pair = rng.integers(1,50,size=(len(axis),2)).astype(float)
    first = trained.predict(axis,groups,pair)
    other = trained.predict(axis,groups,pair[::-1])
    last = trained.predict(axis,groups,pair)
    assert first.shape==(149,len(axis)) and np.isfinite(first).all()
    np.testing.assert_array_equal(first,last)
    np.testing.assert_array_equal(first[:115],ref.external)
    np.testing.assert_array_equal(first[:145],other[:145])
    assert np.any(first[145:]!=other[145:])
    with pytest.raises(ValueError):
        trained.predict(axis,groups,np.stack([pair,pair],axis=-1))


def mock_input(root,ref,extra=None):
    site = "NYU"
    packet = dict(common=np.arange(len(ref.chromosome)),chromosome=ref.chromosome,
                  groups=bank.split.split_axis(ref.chromosome),pair=np.ones((len(ref.chromosome),2)))
    if extra:
        packet.update(extra)
    name = site+"_0.npz"
    np.savez(root/name,**packet)
    return name,bank.sha(root/name)


def test_single_file_loader_and_output(tmp_path,monkeypatch,toy):
    ref,_ = toy
    monkeypatch.setattr(bank,"MIN_GENES",20)
    name,pin = mock_input(tmp_path,ref)
    axis,chrom,groups,pair = bank.load_pair(tmp_path,name,pin,ref)
    assert len(pair)==len(chrom)==len(groups)==len(axis)
    out = np.repeat(ref.external[:1,:,None],149,axis=0).repeat(2,axis=2)
    folder = tmp_path/"output"
    pin2 = bank.save(folder,axis,chrom,groups,out,2)
    assert pin2==bank.sha(folder/"forecasts.npz")
    with np.load(folder/"forecasts.npz") as f:
        assert set(f)=={"labels","common","chromosome","groups","predictions"}
        np.testing.assert_array_equal(f["labels"],bank.METHODS)
        np.testing.assert_array_equal(f["predictions"],out)
    with pytest.raises((ValueError,FileExistsError)):
        bank.save(folder,axis,chrom,groups,out,2)
    with pytest.raises(ValueError):
        bank.save(tmp_path/"bad",axis,chrom,groups,out*np.nan,2)
    with pytest.raises(ValueError):
        bank.load_pair(tmp_path,name,"0"*64,ref)


@pytest.mark.parametrize("fault",["extra","rotations","negative","fraction","nan","control","axis","groups","chrom"])
def test_query_fail_closed(tmp_path,monkeypatch,toy,fault):
    ref,_ = toy
    monkeypatch.setattr(bank,"MIN_GENES",20)
    n = len(ref.chromosome)
    pair = np.ones((n,2))
    changes = {"extra":{"raw":pair},"rotations":{"pair":pair[:,:,None]},"negative":{"pair":-pair},
               "fraction":{"pair":pair*.5},"nan":{"pair":pair*np.nan},"control":{"pair":pair[:,:1]},
               "axis":{"common":np.arange(n)[::-1]},"groups":{"groups":np.zeros(n)},
               "chrom":{"chromosome":ref.chromosome[::-1]}}
    name,pin = mock_input(tmp_path,ref,changes[fault])
    with pytest.raises(ValueError):
        bank.load_pair(tmp_path,name,pin,ref)


def test_release_guard_precedes_control_access(tmp_path,monkeypatch):
    monkeypatch.setattr(bank,"ROOT",tmp_path)
    monkeypatch.setattr(bank,"inputs",lambda *a:pytest.fail("Opened target before binding lock"))
    with pytest.raises(ValueError):
        bank.release("drug","e"*64,"a"*64)
    (tmp_path/"frozen.sha256").write_text("wrong")
    with pytest.raises(ValueError):
        bank.release("drug","e"*64,"a"*64,authorized=True)


def test_input_manifest_is_separate_and_complete(tmp_path,monkeypatch):
    monkeypatch.setattr(bank,"INPUTS",tmp_path)
    root = tmp_path/"drug"/"issued"
    root.mkdir(parents=True)
    spec = bank.SITES["drug"]
    files = {f"{site}_{j}.npz":"0"*64 for site,n in spec.items() for j in range(n)}
    correct = dict(study=816,experiment="drug",sites=spec,acquisition="b"*64,synthetic=False,files=files)
    path = root/"issued.json"
    path.write_text(json.dumps(correct))
    assert bank.inputs("drug",bank.sha(path))==(root,files)
    for alt in (dict(study=811),dict(experiment="state"),dict(synthetic=True),dict(sites={"NYU":2}),
                dict(files={**files,"NYU_2.npz":"0"*64}),dict(files={})):
        path.write_text(json.dumps(dict(correct,**alt)))
        with pytest.raises(ValueError):
            bank.inputs("drug",bank.sha(path))
