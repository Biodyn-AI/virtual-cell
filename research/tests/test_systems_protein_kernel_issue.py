import numpy as np
import pytest

from scripts import systems_protein_kernel_issue as study


def test_access_budget_has_no_private_answer_or_third_label(tmp_path):
    permitted=study.readable(tmp_path,'Turku')
    short=[str(p.relative_to(tmp_path)) for p in permitted]
    assert not any('score_only' in k for k in short)
    assert sum('/folds/Turku/' in k for k in short)==2
    assert not any('/folds/Turku/Turku' in k for k in short)
    assert not any('/folds/Boston/' in k for k in short)
    assert any('ribosome-transit/issued/Turku.npz' in k for k in short)


def test_features_handle_constant_and_missing_sources():
    raw=np.array([[0.,2.,np.nan],[5.,2.,2.],[10.,2.,2.]])
    z=study.standardize(raw)
    assert abs(z).max()<=3. and np.isfinite(z).all()
    assert z[0,2]==0. and (z[:,1]==0.).all() and z[0,0]<z[2,0]


def test_same_features_are_used_for_challengers():
    rng=np.random.default_rng(42)
    n=75
    x=[rng.normal(size=(n,4)) for i in range(3)]
    y=[rng.normal(size=n) for i in range(2)]
    mask=[np.ones(n,bool) for i in range(2)]
    valid=np.arange(n)%3!=0
    p=study.challengers(x,mask,y,valid)
    assert set(p)=={'ridge_all','tree_all'}
    for _,v in p.items():
        assert v.shape==(n,) and np.isfinite(v).all() and not v[~valid].any()
    with pytest.raises(ValueError):
        study.challengers(x,mask,y+[y[0]],valid)
