"""Small tests of the 721 matched-information controls."""
import numpy as np
import pytest

from scripts import systems_rna_trees_issue as trees
from scripts import systems_rna_filter_issue as source


def toy(n=80):
    rng = np.random.default_rng(721)
    experts = rng.normal(size=(n,6,2,4)).astype('f')
    present = rng.random(experts.shape)>.2
    present[...,0] = True
    experts[~present] = 0.
    full = np.concatenate([experts,abs(experts),present],axis=-1)
    y = rng.normal(size=(n,6))
    y[::7] = np.nan
    return (full,experts,present),y,np.arange(n)%4


def test_label_mask_median_and_forest_unit():
    y = np.arange(6000*6,dtype=float).reshape(-1,6)
    y[1::20] = np.nan
    hold = np.arange(len(y))%4==0
    genes,z = trees.training(y,hold)
    allowed = np.flatnonzero(~hold&np.isfinite(y).all(1))
    np.testing.assert_array_equal(genes,allowed)
    np.testing.assert_array_equal(z,(y[allowed]-np.median(y[allowed],axis=0)).astype('f'))
    selection = trees.forest_sample(len(genes),42)
    assert len(selection)==len(set(selection))==4096 and np.all(np.diff(selection)>0)
    assert selection.min()>=0 and selection.max()<len(genes)
    np.testing.assert_array_equal(selection,trees.forest_sample(len(genes),42))
    np.testing.assert_array_equal(trees.forest_sample(7,42),np.arange(7))
    with pytest.raises(ValueError):
        trees.training(y,~np.isfinite(y[:,0])&False)
    with pytest.raises(ValueError):
        trees.training(y,np.ones(len(y),bool))


def test_target_scope_and_residual_identity(monkeypatch):
    x,y,groups = toy()
    hold = groups==2
    ids,target = trees.training(y,hold)
    captured = []
    class Constant:
        def fit(self,X,y,sample_weight):
            captured.append((X,y,sample_weight))
            return self

        def predict(self,X):
            assert np.array_equal(X,x[0][hold,:,0].reshape(len(X),-1))
            return np.full(len(X),.3)
    monkeypatch.setattr(trees,'model',lambda key,seed: Constant())
    predictions = trees.fit(x,ids,target,hold,1)
    assert list(predictions)==['boost','residual','forest']
    np.testing.assert_array_equal(predictions['boost'],.3)
    np.testing.assert_array_equal(predictions['forest'],.3)
    mean = np.array([a[m].mean(dtype=float) for a,m in zip(
        x[1].reshape(-1,4),x[2].reshape(-1,4),strict=True)]).reshape(len(y),6,2)
    np.testing.assert_allclose(predictions['residual'],.3+mean[hold,:,0],atol=1.e-12)
    for i,(X,observed,w) in enumerate(captured):
        assert np.array_equal(X,x[0][ids].reshape(-1,x[0].shape[-1]))
        np.testing.assert_allclose(w,np.tile([2/3,1/3],len(ids)*6))
        expected = np.repeat(target.ravel(),2)
        if i==1:
            expected = expected-mean[ids].ravel()
        np.testing.assert_allclose(observed,expected,rtol=0.,atol=1.e-12)


def test_change_held_labels_and_verify_deterministic_predictions():
    x,y,groups = toy(140)
    hold = groups==1
    original = trees.fit(x,*trees.training(y,hold),hold,72104)
    y[hold] = -1.e20
    altered = trees.fit(x,*trees.training(y,hold),hold,72104)
    for name in original:
        np.testing.assert_array_equal(original[name],altered[name])
        assert original[name].shape==(hold.sum(),6)
        assert np.isfinite(original[name]).all()
    ids,z = trees.training(y,hold)
    with pytest.raises(ValueError):
        trees.fit(x,np.r_[np.flatnonzero(hold)[0],ids[1:]],z,hold,1)


def test_crossfit_predicts_all_genes_even_without_exon(monkeypatch):
    x,y,groups = toy()
    visits=[]
    def mock(inputs,ids,target,hold,seed):
        assert not hold[ids].any() and np.isfinite(y[ids]).all()
        assert np.array_equal(hold,groups==len(visits))
        visits.append(seed)
        return {k:np.full((hold.sum(),6),seed) for k in trees.METHODS}
    monkeypatch.setattr(trees,'fit',mock)
    anchors,checks = trees.crossfit(x,y,groups,2)
    assert visits==[72120,72121,72122,72123] and len(checks)==4
    for v in anchors.values():
        np.testing.assert_array_equal(v,np.repeat((72120+groups)[:,None],6,axis=1))
    with pytest.raises(ValueError):
        trees.crossfit(x,y,groups%3,1)


def test_clocks_late_reference_and_axis():
    anchors = np.random.default_rng(7).normal(size=(3,14,6))
    ref = np.random.default_rng(721).normal(size=(16,14))
    before = np.array(source.CLOCKS)<=480
    fixed,tail = trees.curves(anchors,ref)
    np.testing.assert_array_equal(fixed[before],tail[before])
    for i,minute in enumerate(source.TIMES):
        np.testing.assert_array_equal(fixed[list(source.CLOCKS).index(minute)],anchors.mean(0)[:,i])
    np.testing.assert_array_equal(fixed[0],0.)
    np.testing.assert_allclose(tail[-1]-fixed[-1],ref[-1]-ref[list(source.CLOCKS).index(480)])
    invalid = fixed.copy()
    invalid[1,2]+=1.
    with pytest.raises(AssertionError):
        trees.validate_curves(anchors,ref,invalid,tail)


def test_plan_and_719_pins_are_independent():
    sources = trees.frozen_source()
    assert sources=={k:source.digest(source.REPO/k) for k in source.CODE}
    assert set(trees.METHODS)=={'boost','residual','forest'}
    assert len(set(trees.NAMES))==12


def test_real_719_design_rejects_other_harvest_information():
    from scipy import sparse
    rng = np.random.default_rng(59)
    n = 52
    a = rng.normal(size=(3,4,n,7))
    packet = dict(pair_log2fc=a,pair_mad=np.abs(a),pair_variance=a**2,
                  pair_baseline=rng.uniform(3.,10.,size=(3,4,n)),retained=np.full((4,n),12),
                  single_log2fc=rng.normal(size=a.shape))
    graph = tuple(sparse.csr_matrix(rng.integers(-1,2,(n,7))) for _ in range(3))
    bio = (rng.normal(size=(n,6,3)),rng.normal(size=(n,8)),np.full(n,120.),graph)
    hold = np.arange(n)%4==2
    inputs,y = source.sample(packet,1)
    original = source.design(inputs,*bio,'filter')
    original_train = trees.training(y,hold)
    for k in ('pair_log2fc','pair_mad','pair_variance','pair_baseline','single_log2fc'):
        packet[k][[0,2]] += 123.
    packet['single_log2fc'][1,0,hold] += 456.
    altered,labels = source.sample(packet,1)
    replay = source.design(altered,*bio,'filter')
    for a,b in zip(original,replay,strict=True):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(original_train,trees.training(labels,hold),strict=True):
        np.testing.assert_array_equal(a,b)


def test_input_allowlist_has_no_fitted_or_test_programs():
    from pathlib import Path
    root = Path('/Volumes/EXTERNAL_USB/isolation_test')
    files = source.source_paths(root)
    permitted = {p.relative_to(root).parts[0] for p in files}
    assert permitted=={'2026-12-18-systems-'+t for t in
                       ('atlas','architecture','setpoint','harvests','harvests-wide','stability')}
    check = source.guard(files)
    check('open',(str(files[0]),'r',0))
    for k in ('other/score_only/RNA.npz','rna-filter/issued/issued.json','rna-filter/issued/folds.npz'):
        with pytest.raises(PermissionError):
            check('open',(str(root/('2026-12-18-systems-'+k)),'r',0))
