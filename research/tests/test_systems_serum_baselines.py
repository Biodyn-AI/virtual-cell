"""Study 757. Only artificial RNA, annotations, memberships and chromosomes."""
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest
from scipy import sparse

from scripts import systems_polysomes_context as original
from scripts import systems_serum_baselines as serum
from scripts import systems_serum_split as split


def fixture(r=2, n=96):
    rng = np.random.default_rng(757)
    chromosome = np.array([f"chr{j%8}" for j in range(n)])
    groups = split.split_axis(chromosome)
    raw = rng.integers(1,80,(n,2,2,r)).astype(float) * (1+groups[:,None,None,None])
    raw[::7,0,0,0] = 0.
    raw[2] = 0.
    source = rng.normal(size=(n,13))
    source[:,:2] = rng.integers(0,2,(n,2))
    blocks = dict(source=source,estradiol=rng.normal(size=(n,21)),
                  architecture=rng.normal(size=(n,22)))
    graph = [sparse.csr_matrix(rng.normal(size=(n,k))) for k in (3,7,9)]
    priors = dict(blocks=blocks,graph=graph,chromosome=chromosome)
    return raw, groups, priors


def setup_blocks(priors):
    blocks = dict(priors["blocks"])
    blocks["permuted"] = original.shuffle(blocks["source"],priors["chromosome"])
    return blocks


def untouched(*args, **kwargs):
    pytest.fail("No assessment access in the forecasting procedure")


@pytest.mark.parametrize("held", [(1,), (1,3)])
def test_fit_boundary_and_independent_query_rotations(monkeypatch, held):
    raw, groups, priors = fixture(4)
    finite = raw.copy()
    raw[np.isin(groups,held),1] = np.nan
    train = split.training(finite,groups,held,.1)
    blocks = setup_blocks(priors)
    rotations = []

    def spy(index, x, labels, *_):
        np.testing.assert_array_equal(index,train["indices"])
        np.testing.assert_array_equal(x,train["x"])
        for key in ("poly","total","y"):
            np.testing.assert_array_equal(labels[key], train["labels"][key])

        def predict(test, query, rotation):
            rotations.append(rotation)
            expected = split.query(finite[:,0,:,rotation],groups,held,.1)
            np.testing.assert_array_equal(query,expected["x"])
            np.testing.assert_array_equal(test,expected["indices"])
            return {"view":query[:,2]}

        return predict

    monkeypatch.setattr(serum,"fit_experts",spy)
    monkeypatch.setattr(split,"score",untouched)
    fit = serum.predict_split(raw,groups,held,.1,blocks,priors["graph"],"integrated")
    assert rotations == list(range(4))
    np.testing.assert_array_equal(fit["features"][:,:,2],fit["values"]["view"])


@pytest.mark.parametrize("mode", ["integrated","assay_only"])
@pytest.mark.parametrize("r,q", [(2,.1),(4,1.)])
def test_original_stacking_parity_with_independent_inner_scaling(monkeypatch, mode, r, q):
    raw, groups, priors = fixture(r)
    blocks = setup_blocks(priors)
    rng = np.random.default_rng(754)
    cache = {}
    outer = 1
    raw[groups==outer,1] = np.nan
    train = np.flatnonzero(groups != outer)
    truth = np.full((len(raw),r),np.nan)
    features = np.full((len(raw),r,6),np.nan)
    names = ["direct_tree","xgb","smooth","696.joint"]
    if mode=="integrated":
        names.append("graph_tf")
    for inner in (outer,0,2,3):
        held = tuple(sorted({inner,outer}))
        test = np.flatnonzero(np.isin(groups,held))
        x = np.stack([split.query(raw[:,0,:,k],groups,held,q)["x"] for k in range(r)],axis=1)
        values = {k:rng.normal(size=(len(test),r)) for k in names}
        cache[held] = dict(indices=test,features=x,values=values)
        part = groups==inner
        features[part] = x[groups[test]==inner]
        if inner != outer:
            # Independent verification of the two training-group median denominators.
            allowed = raw[~np.isin(groups,held)]
            scale = np.nanmedian(np.where(allowed>0,allowed,np.nan),axis=0)
            levels = np.log2(1+raw[part]/(q*scale))
            delta = levels[:,1] - levels[:,0]
            for k in range(r):
                keep = np.arange(r)!=k
                truth[part,k] = delta[:,1,keep].mean(1)-delta[:,0,keep].mean(1)
            anchor = np.log2(1+1/q)
            np.testing.assert_allclose(features[part,:,:2],
                                       levels[:,0].transpose(0,2,1)-anchor,atol=1e-14)
            # Rows of a paired omission belonging to the outer group must never be used.
            x[groups[test]==outer] = np.nan
            for estimate in values.values():
                estimate[groups[test]==outer] = np.nan
    monkeypatch.setattr(split,"score",untouched)
    actual = serum.combine(raw,groups,q,outer,cache,blocks,mode)
    monkeypatch.setattr(original,"inner_targets",lambda *_:(train,features[train],truth[train]))
    expected = original.combine({"features":features},None,None,groups,outer,cache,blocks,mode)
    for k in expected["values"]:
        np.testing.assert_array_equal(expected["values"][k],actual["values"][k])
    assert expected["diagnostic"] == actual["diagnostic"]


def test_all_27_estimates_ignore_held_outcomes_and_other_rotation(monkeypatch):
    # Use enough rows to avoid degenerate trees and nearly collinear stack inputs.
    raw, groups, priors = fixture(n=512)
    altered = raw.copy()
    altered[groups==0,1] *= 10000.
    altered[groups==0,0,:,1] += 5000.
    monkeypatch.setattr(split,"score",untouched)
    guard_calls = []
    with tempfile.TemporaryDirectory() as work:
        forecasts = []
        for j, values in enumerate((raw,altered)):
            folder = Path(work)/str(j)
            forecasts.append(serum.run_mode(values,groups,.1,priors,"integrated",folder,
                                            lambda:guard_calls.append(1)))
            assert len(list(folder.glob("*.npz"))) == 10
            info = json.loads((folder/"coefficients.json").read_text())
            assert list(info) == ["0","1","2","3"]
            if j:
                for key, value in info["0"].items():
                    if key == "names":
                        assert value == previous[key]
                    else:
                        np.testing.assert_allclose(value, previous[key], rtol=0., atol=1e-8)
            previous = info["0"]
            with np.load(folder/"0.npz",allow_pickle=False) as archive:
                assert not {"features","labels","y","x","raw"} & set(archive.files)
                np.testing.assert_array_equal(archive["indices"],np.flatnonzero(groups==0))
                for name in set(archive.files)-{"indices"}:
                    np.testing.assert_array_equal(archive[name],forecasts[j][name][groups==0])
    assert len(guard_calls)==28
    roster = Path(__file__).resolve().parents[1]/"results/systems_polysomes_context_rehearsal.json"
    assert list(forecasts[0]) == json.loads(roster.read_bytes())["methods"][115:142]
    for name in forecasts[0]:
        np.testing.assert_allclose(forecasts[0][name][groups==0,0],
                                   forecasts[1][name][groups==0,0], rtol=0., atol=1e-8)


def test_reject_incompatible_axis_or_missing_prior():
    raw, groups, priors = fixture()
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work)/"test"
        for bad in (groups+1,(groups+1)%4,groups[:-1]):
            with pytest.raises(ValueError):
                serum.run_mode(raw,bad,.1,priors,"integrated",dest,untouched)
        with pytest.raises(ValueError):
            serum.run_mode(raw,groups,.1,priors,"unknown",dest,untouched)
        with pytest.raises(ValueError):
            serum.run_mode(raw,groups,.1,dict(priors,graph=priors["graph"][:2]),
                           "integrated",dest,untouched)
        assert not dest.exists()


@pytest.mark.parametrize("mode,remove", [("no_architecture",("architecture",)),
                                        ("no_estradiol",("estradiol",)),
                                        ("assay_only",("source","architecture","estradiol"))])
def test_excluded_prior_does_not_change_expert(mode, remove):
    raw, groups, priors = fixture()
    blocks = setup_blocks(priors)
    original_fit = serum.predict_split(raw,groups,(1,),1.,blocks,priors["graph"],mode)
    for name in remove:
        blocks[name] = blocks[name][::-1].copy()
    graph = [matrix[::-1] for matrix in priors["graph"]] if mode=="assay_only" else priors["graph"]
    revised = serum.predict_split(raw,groups,(1,),1.,blocks,graph,mode)
    assert ("graph_tf" in revised["values"]) == (mode!="assay_only")
    for name, value in original_fit["values"].items():
        np.testing.assert_allclose(value,revised["values"][name],rtol=0.,atol=1e-12)
