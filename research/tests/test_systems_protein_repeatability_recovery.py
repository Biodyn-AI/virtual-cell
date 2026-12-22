"""The smaller 875 design must reproduce projections without the unused controls."""
import numpy as np
import pytest
from scripts import systems_protein_repeatability_recovery as source


def test_recover_preserves_predictions_and_all_products():
    rng=np.random.default_rng(960)
    keep=np.sort(rng.choice(194,70,replace=False))
    prediction=rng.uniform(size=(215,11,6))
    terms=rng.normal(size=(11,6,194))
    y=rng.uniform(size=(11,6))
    w=np.zeros(409)
    w[:215]=1/215
    w[215+keep]=rng.normal(size=70)/100
    ids=source.columns(keep,w)
    bank=source.compact(prediction,terms,keep)
    expected=source.old.model.predict(prediction,terms,w[None])[0]
    np.testing.assert_allclose(source.baseline(bank,w[ids]),expected,atol=2.e-14)
    gram=source.old.model.moments(prediction,terms,y)
    np.testing.assert_allclose(source.moments(bank,y),gram[np.ix_(ids,ids)],atol=2.e-14)
    w[215+np.setdiff1d(np.arange(194),keep)[0]]=1.e-6
    with pytest.raises(ValueError):
        source.columns(keep,w)


def test_refuse_training_on_either_member_of_pair():
    r=dict(pair=['Stanford','Berlin'],allowed=['Miami','Melbourne','CAVA','Immuno'],
           inner={'Miami':dict(training=['Melbourne','CAVA','Immuno'])})
    assert source.old.training(0,r,'Miami')==r['inner']['Miami']['training']
    for name in ('Stanford','Berlin'):
        with pytest.raises(ValueError):
            source.old.training(0,r,name)
    r['inner']['Miami']['training'][0]='Berlin'
    with pytest.raises(ValueError):
        source.old.training(0,r,'Miami')
