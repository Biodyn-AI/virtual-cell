"""One-person use of the registered five-expert forecast."""
from hashlib import sha256
import numpy as np
import pytest

from scripts import panel_adaptive_predictor as predictor


def test_standalone_forest_matches_registered_estimator():
    from scripts.repeat_surface_baselines import local_models
    rng = np.random.default_rng(216)
    x,y,q = (rng.poisson(1.7,(n,d)) for n,d in [(128,7),(128,6),(8,7)])
    expected = next(value for name,value in local_models(x,y,q) if name=='forest_shared_8')
    np.testing.assert_array_equal(predictor.forest(x,y,q),expected.astype(np.float32))


def example(root):
    rng = np.random.default_rng(77)
    source = root/'packet.npz'
    ids = np.arange(768).astype(str)
    np.savez(source,ids=ids,reference_ids=np.arange(768,896).astype(str),
             x=rng.integers(1,10,(128,7)),y=rng.integers(0,32,(128,6)),query=rng.integers(1,10,(768,7)))
    cdf = np.broadcast_to(np.linspace(0,1,64,dtype=np.float32),(768,6,64))
    for label in ('kumo','tabdpt'):
        (root/label).mkdir()
        np.savez(root/label/source.name,source=sha256(source.read_bytes()).hexdigest(),ids=ids,cdf=cdf)
    return source,cdf


def test_prediction_without_bank_or_labels(tmp_path,monkeypatch):
    source,expected = example(tmp_path)
    monkeypatch.setattr(predictor,'personalized',lambda state,sample:dict(observed=expected,sparse=expected))
    monkeypatch.setattr(predictor,'forest',lambda *args:expected)
    result = predictor.forecast(source,tmp_path,None,predictor.specification())
    np.testing.assert_array_equal(result['cdf'],expected)
    assert result['model']=='adaptive'
    assert list(result['markers'])==['CD4','CD8','CD14','CD19','CD56','CD45RA']
    assert result['source']==sha256(source.read_bytes()).hexdigest()


def test_stale_public_estimate_rejected_before_neural_inference(tmp_path):
    source,expected = example(tmp_path)
    np.savez(tmp_path/'kumo'/source.name,source='wrong',ids=np.arange(768).astype(str),cdf=expected)
    with pytest.raises(ValueError,match='Inconsistent'):
        predictor.forecast(source,tmp_path,None,predictor.specification())
