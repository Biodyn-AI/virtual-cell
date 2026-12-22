import numpy as np
import pytest

from scripts import panel_antibody_predictor as predictor


def test_output_order_and_previous_contest_unchanged(monkeypatch):
    x = np.zeros((128,20))
    query = np.zeros((768,20))
    previous = {'consensus':np.array([.5]), 'joint':np.array([.3])}
    new = {name:np.array([.6]) for name in ('stable_joint','spectrum_joint','stable_marker',
                                             'spectrum_marker','continued','marker')}
    monkeypatch.setattr(predictor.layer,'additional',lambda nets,sample:(new,None,None))
    monkeypatch.setattr(predictor.layer,'columns',lambda *args:(np.array([.55]),{}))
    monkeypatch.setattr(predictor.layer,'correct',lambda start,terms,weights:start)
    field = predictor.extend(previous,dict(x=x,query=query),{},old_nets={})
    assert list(previous)==['consensus','joint']
    assert list(field)[-1]=='antibody' and len(field)==20
    assert field['joint'][0]==.3 and field['marker_5'][0]==.6
    assert field['marker_consensus'][0]==pytest.approx(.55)


def test_wrong_weights_or_bad_queries_cannot_be_used(tmp_path,monkeypatch):
    monkeypatch.setattr(predictor,'models',lambda root:({},dict(model='wrong')))
    with pytest.raises(ValueError):
        predictor.checked(tmp_path,{'hashes':{}})
    file = tmp_path/'sample.npz'
    np.savez(file,x=np.ones((128,20)),query=np.ones((768,20)),y=np.ones((128,7)),outcome=[1])
    with pytest.raises(ValueError):
        predictor.predict(tmp_path,file)
