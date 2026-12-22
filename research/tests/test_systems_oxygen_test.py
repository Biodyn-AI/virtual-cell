"""Exercise the acquisition boundary without downloading real measurements."""
from itertools import product

import numpy as np
import pytest

from scripts import systems_oxygen_test as run


def test_serial_bound_against_exhaustive_chromosome_draws():
    rng = np.random.default_rng(1902)
    counts = np.array([3,5,7,19])
    rivals = rng.normal(.8,.9,size=(4,6))*counts[:,None]
    draws = np.asarray(list(product(range(4),repeat=4)))
    gains = (rivals[draws].sum(1)/counts[draws].sum(1)[:,None]).min(1)
    for alpha in (.25, .02, run.ALPHA):
        bound = run.sensitivity(rivals,counts,alpha)
        assert bound['support'] == pytest.approx(gains.min())
        assert (gains<bound['lower']-1.e-12).mean() <= alpha
        assert bound['lower'] >= bound['support']
        assert np.isfinite(bound['exponential'])
    assert run.sensitivity(counts[:,None]*2.,counts)['lower']==pytest.approx(2.)


def test_tighter_than_extreme_when_monotone():
    differences = np.ones((25,2))
    differences[0] = [-.1,2.]
    bound = run.sensitivity(differences,np.ones(25))
    assert bound['lower']>0
    assert bound['support']<0
    with pytest.raises(ValueError):
        run.sensitivity(differences,np.zeros(25))


def test_historical_and_new_settings():
    assert list(run.panels(False)) == [
        'Barcelona_primary','Karolinska_primary','Barcelona_sensitivity','Karolinska_sensitivity']
    assert len(run.METHODS)==len(set(run.METHODS))==173
    assert sum(1+3*j for j in range(len(run.METHODS)-1))==44290
    assert run.ROOT != run.PRIVATE and run.ROOT.parent==run.PRIVATE.parent


def test_unknown_lock_or_url_stops_before_access(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr(run,'PRIVATE',tmp_path/'private')
    with pytest.raises(ValueError):
        run.acquire('1'*64,False)
    assert not (tmp_path/'private').exists()
    with pytest.raises(ValueError):
        run.fetch('https://invalid.example/file.txt.gz')


@pytest.mark.skipif(not (run.BASE/run.reader.DESIGN).is_file(), reason="Pinned external metadata required")
def test_synthetic_assembly_and_median_isolation(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr(run,'PRIVATE',tmp_path/'private')
    monkeypatch.setattr(run,'fetch',lambda *_:pytest.fail("Unexpected network access"))
    pin = run.acquire(None,True)
    receipt = run.receipt(tmp_path/'mock/issued.json',pin)
    assert receipt['synthetic'] is True and not (tmp_path/'private').exists()
    coords = []
    for site in run.SITES:
        axis,raw = run.old.load_site(tmp_path/'mock',pin,site,None,True)
        np.testing.assert_array_equal(raw, run.fake_counts(site,len(run.roster.reference().genes))[axis])
        coords.append(axis)
        group = run.split.split_axis(np.asarray(run.roster.reference().chromosome)[axis])
        v = run.split.training(raw,group,(0,),.1)
        raw[group==0,1] += 1.e6
        w = run.split.training(raw,group,(0,),.1)
        for k in ('total','poly','y'):
            np.testing.assert_array_equal(v['labels'][k],w['labels'][k])
        with pytest.raises(ValueError):
            run.old.load_site(tmp_path/'mock',pin,site,None,False)
    np.testing.assert_array_equal(*coords)


def test_forecast_bank_requires_each_panel_and_all_names(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'ROOT',tmp_path)
    folder = tmp_path/'mock'
    folder.mkdir()
    pin = run.write(folder/'issued.json',dict(synthetic=True,lock=None,files={}))
    bank = tmp_path/'synthetic'
    bank.mkdir()
    with pytest.raises(FileNotFoundError):
        run.freeze(bank,pin,None,True)
    for name in run.panels(True):
        dest = bank/name
        dest.mkdir()
        run.write(dest/'issued.json',dict(setting=name,acquisition=pin,lock=None,synthetic=True,
                                         methods=run.METHODS[:-1],files={}))
    with pytest.raises(ValueError):
        run.freeze(bank,pin,None,True)


@pytest.mark.skipif(not (run.BASE/run.reader.DESIGN).is_file(),reason="Pinned external metadata required")
def test_contract_matches_new_sources_and_pins_predecessors():
    lock = run.inputs()
    assert lock['protocol']==run.PLAN_PIN and lock['algorithm']==run.scorer.PLAN
    assert lock['sites']==list(run.SITES)
    assert lock['archives'][run.reader.DESIGN]==run.reader.DESIGN_PIN
    assert lock['files'][run.reader.SHARED]==run.reader.SHARED_PIN
    assert not any('frozen-data' in k for k in lock['archives'])


def test_prior_is_already_restricted_to_chosen_genes():
    source = np.arange(60.).reshape(20,3)
    axis = np.array([3,5,11,14,18])
    prior = dict(blocks=dict(source=source[axis]))
    np.testing.assert_array_equal(run.selected_source(prior,axis), source[axis])
    with pytest.raises(ValueError):
        run.selected_source(prior,axis[:3])
