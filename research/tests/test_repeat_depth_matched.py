"""An orthogonal error decomposition within recorded signal and detection groups."""
import numpy as np
import pytest

from scripts.repeat_depth_matched import components, strata, resolve
from scripts.repeat_surface_score import WIDTHS, GRID


def test_splitting_error_tracks_within_pattern_and_group_bias():
    cdf = np.array([.1,.2,.6,.8])[:,None,None]*np.ones((4,2,64))
    labels = np.array([[0,2],[4,2],[0,2],[3,0]])
    groups = np.array([0,0,1,1])
    residual = cdf-(labels[...,None]<=GRID[:-1])
    total,global_shift,group_shift,remaining = components(cdf,labels,groups)
    np.testing.assert_allclose(total,global_shift+group_shift+remaining)
    np.testing.assert_allclose(global_shift,residual.mean(0)**2@WIDTHS)
    np.testing.assert_allclose(remaining,((residual[::2]-residual[1::2])**2@WIDTHS).mean(0)/4)
    whole = components(cdf,labels,np.zeros(4,int))
    np.testing.assert_allclose(whole[2],0,atol=1.e-12)
    np.testing.assert_allclose(whole[3],residual.var(0)@WIDTHS)
    singles = components(cdf,labels,np.arange(4))
    np.testing.assert_allclose(singles[3],0,atol=1.e-12)


def test_matching_uses_only_total_and_occupancy():
    x = np.array([[8,0,0],[4,4,0],[0,8,0],[4,0,5],[2,3,3]])
    band,strict = strata(x)
    assert len(set(band))==1
    assert strict[0]==strict[2]
    assert len(set(strict))==4
    with pytest.raises(ValueError):
        strata(np.zeros_like(x))


def test_coefficient_order_for_new_and_earlier_pairs():
    bank = {'a':np.array([2.]),'b':np.array([6.])}
    assert resolve('25:a+b',bank,{})[0]==5.
    assert resolve('75:a+b',bank,{})[0]==3.
    assert resolve('a+b',bank,{})[0]==4.
    assert resolve('uk:a+b',bank,{'a+b':.25})[0]==3.


@pytest.mark.parametrize('protocol',[213,214,215])
def test_narrow_panel_uses_its_own_reference_budget(protocol,monkeypatch,tmp_path):
    import gzip
    import json
    from hashlib import sha256
    from scripts import repeat_depth_matched as audit

    raw = json.dumps({'methods':['base','model']}).encode()
    study = dict(primary={'winner':'base'},conventional={'winner':'base'},
                 methods=['base','model'],donors=['example'])
    archive = gzip.compress(json.dumps(dict(protocol=protocol,nominee='model',sites={'here':study})).encode())
    replay = dict(protocol=protocol,score_sha256=sha256(archive).hexdigest(),
                  sites={'here':{'bank_sha256':sha256(raw).hexdigest()}})
    def reader(root,path,registered,*,protocol):
        assert protocol==replay['protocol']
        raise RuntimeError('Reached the correct validation path')
    monkeypatch.setattr(audit,'sparse_forecast',reader)
    (tmp_path/'replay.json').write_text(json.dumps(replay))
    (tmp_path/'here_bank.json').write_bytes(raw)
    with pytest.raises(RuntimeError,match='correct validation'):
        audit.measure(tmp_path,archive)
