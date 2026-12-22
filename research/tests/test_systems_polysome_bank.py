"""Study 840. Synthetic checks and opt-in reproduction of the historical 837 NYU panel."""
import os

import numpy as np
import pytest
from scipy import sparse

from scripts import systems_polysome_bank as b
from scripts import systems_polysome_coupling as coupling
from scripts import systems_polysome_input as old
from scripts import systems_polysome_programs as studies
from scripts import systems_polysome_reliability as reliability
from scripts.systems_serum_reader import BASE, receipt


def artificial(r):
    random = np.random.default_rng(840)
    n = 64
    visible = random.poisson(12,size=(r,n,3)).astype(float)
    groups = np.arange(n)%4
    bio = random.normal(size=(n,8))
    priors = tuple(sparse.csr_matrix(random.normal(size=(n,3))) if i<3 else random.normal(size=(n,4))
                   for i in range(5))
    archive = (random.normal(size=(240,18)),random.normal(size=(240,2)),np.ones(240))
    return visible,groups,.1,bio,priors,archive


@pytest.mark.parametrize("r",[2,3,5])
def test_order_and_visible_estimates(r):
    visible,groups,q,bio,priors,archive = artificial(r)
    values = b.bank(visible,groups,q,bio,priors,archive)
    assert b.LABELS==coupling.LABELS and len(set(b.LABELS))==34
    assert values.shape==(len(groups),r,34) and values.dtype==np.float64 and np.isfinite(values).all()
    for k in range(r):
        direct = old.assay(visible[k],groups,q)
        assert np.array_equal(values[:,k,1],direct[:,3])
        assert np.array_equal(values[:,k,3],direct[:,9])
    if r<5:
        train,target,query = reliability.split(visible,groups==0,q,bio)
        expected,_ = reliability.estimate(train,target,query)
        np.testing.assert_array_equal(values[groups==0,:,9:16],expected)
        programs = studies.model.fold(visible,groups,0,q,bio,priors)
        np.testing.assert_array_equal(values[groups==0,:,16:28],programs)
    else:
        # Other measurements on a held chromosome must not change its index-zero predictions.
        changed = visible.copy()
        changed[1:,groups==0] += 500
        again = b.bank(changed,groups,q,bio,priors,archive)
        np.testing.assert_array_equal(values[groups==0,0],again[groups==0,0])


@pytest.mark.parametrize("bad",["fraction","four","fold","history"])
def test_input_boundaries(bad):
    v,g,q,bio,priors,h = artificial(5)
    if bad=="fraction": v=np.ones((5,len(g),4))
    if bad=="four": v=v[:4]
    if bad=="fold": g[0]=4
    if bad=="history": h=(h[0],h[1][:,1],h[2])
    with pytest.raises(ValueError):
        b.bank(v,g,q,bio,priors,h)


@pytest.mark.skipif(os.environ.get("VHC_TEST_NYU_BANK")!="1",reason="Historical reproduction on EXTERNAL_USB")
def test_historical_nyu():
    prior = BASE/"2026-12-19-systems-polysome-coupling/issued"
    record = receipt(prior/"issued.json","5383c3529d7babf693ec6ead849e682b8b9865b5de2a48aa4e00791d40958849")
    assert record["labels"]==b.LABELS
    name = "NYU_polysome_0.1.npy"
    path = reliability.PRIOR/"NYU.npz"
    _,packets = studies.inputs()
    assert old.digest(path)==packets[path.name] and old.digest(prior/name)==record["files"][name]
    with np.load(path,allow_pickle=False) as table:
        axis,visible = table["axis"],table["visible"]
    chrom,atlas,maps = b.load_reference()
    history = b.train(.1,chrom,atlas)
    result = b.bank(visible,old.split.split_axis(chrom[axis]),.1,atlas[axis],tuple(m[axis] for m in maps),history)
    expected = np.load(prior/name,allow_pickle=False)
    assert result.dtype==expected.dtype and result.shape==expected.shape
    print("Maximum errors by forecast",np.max(abs(result-expected),axis=(0,1)),flush=True)
    np.testing.assert_array_equal(result,expected)
    assert result.tobytes()==expected.tobytes()
