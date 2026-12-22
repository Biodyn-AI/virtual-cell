"""Synthetic family 210 checks with explicit mixtures and bootstrap resamples."""
import hashlib
import json
from itertools import combinations

import numpy as np
import pytest

from scripts import repeat_panel_replay as audit
from scripts.repeat_surface_score import envelope


def test_pairs_and_overflow_match_explicit_distributions():
    grid = np.array([0,2,7,30])
    y = np.array([[30,7],[0,2],[5,33]])
    cdf = np.sort(np.random.default_rng(42).random((5,3,2,3)),axis=-1).astype('float32')
    names = ['a','b','c','d','candidate']
    assert audit.columns(names)==['a','b','c','d','a+b','a+c','a+d','b+c','b+d','c+d','candidate']
    original = list(cdf.astype(float))
    mixtures = [(a+b)/2 for a,b in combinations(original[:-1],2)]
    truth = y[...,None] <= grid[:-1]
    loss = [(((f-truth)**2) @ np.diff(np.log1p(grid))).mean(0)
            for f in original[:-1]+mixtures+original[-1:]]
    np.testing.assert_allclose(audit.per_marker(cdf,y,grid),np.asarray(loss).T,atol=1e-13)


def test_paired_reselection_and_every_fixed_rival():
    names = ['a','b','nominee']
    losses = np.array([[.4,.2,.3],[.1,.7,.3],[.3,.1,.3]])
    draws = 2048
    expected = envelope(losses,names,2,draws=draws,seed=210,detailed=True,
                        alpha=.05/(210*211),two_sites=True)
    stats = audit.verify(losses,names,expected,draws)
    counts = np.random.default_rng(210).multinomial(3,[1/3]*3,draws)
    indices = np.repeat(np.tile(np.arange(3),draws),counts.ravel()).reshape(draws,3)
    replica = losses[indices].mean(1)
    margins = replica[:,:-1].min(1)-replica[:,-1]
    assert stats['seed']==210 and stats['rank']==2 and stats['winner']=='a'
    np.testing.assert_allclose(stats['interval97_5'],np.quantile(margins,[.0125,.9875]),atol=1e-14)
    np.testing.assert_allclose(stats['leave_one_gain'],[-.1,-.15,-.05],atol=1e-14)
    with pytest.raises(AssertionError):
        audit.verify(losses,names,dict(expected,serial_bootstrap_lower=44.),draws)
    expected['every_fixed_rival']['b']['interval95'] = [-1.,1.]
    with pytest.raises(AssertionError):
        audit.verify(losses,names,expected,draws)


def test_same_780_conventional_rivals_only():
    names = [f'm{i}' for i in range(96)]+['cytovi','extra','nominee']
    methods = audit.columns(names)
    labels,indices = audit.conventional(names,methods)
    assert len(labels)==len(set(indices))==781
    assert labels==[methods[i] for i in indices]
    assert labels[-1]=='nominee' and 'm37+cytovi' in labels and 'm38' not in labels


def test_donor_binds_ids_sources_and_forecast_bytes(tmp_path):
    for subdir in ['calibration','final','outcomes']:
        (tmp_path/subdir).mkdir()
    rng = np.random.default_rng(1)
    key = 'Xvir-synthetic'
    ids = np.arange(768)
    names = ['m1','m2','nominee']
    cdf = np.sort(rng.random((3,768,7,64),dtype=np.float32),axis=-1)
    y = rng.integers(0,20,size=(768,7))
    y[0,0] = 3000
    source = tmp_path/'calibration'/(key+'.npz')
    np.savez(source,ids=ids,reference_ids=np.arange(768,896))
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    bank = dict(methods=names,entries={key:hashlib.sha256(cdf).hexdigest()})
    np.savez(tmp_path/'final'/(key+'.npz'),ids=ids,names=names,cdf=cdf,source=source_digest)
    observed = tmp_path/'outcomes'/(key+'.npz')
    np.savez(observed,ids=ids,y=y)
    markers,median,shuffled,overflow = audit.donor(tmp_path,key,bank,rng)
    assert markers.shape==(7,4) and median.shape==(3,) and shuffled.shape==(1000,)
    np.testing.assert_equal(overflow,[1,0,0,0,0,0,0])
    with pytest.raises(ValueError):
        audit.donor(tmp_path,key,dict(bank,entries={key:'a'*64}),rng)
    np.savez(observed,ids=ids[::-1],y=y)
    with pytest.raises(ValueError):
        audit.donor(tmp_path,key,bank,rng)
    np.savez(observed,ids=ids,y=y)
    np.savez(source,ids=ids,reference_ids=np.arange(769,897))
    with pytest.raises(ValueError):
        audit.donor(tmp_path,key,bank,rng)


def test_authorization_and_same_nominee_for_both_sites(tmp_path):
    digests = {}
    for site in ('NIH','Xvir'):
        bank = tmp_path/(site+'_bank.json')
        bank.write_text(json.dumps({'methods':['a','b'],'nominee':'b'}))
        digests[site] = hashlib.sha256(bank.read_bytes()).hexdigest()
    (tmp_path/'authorized.json').write_text(json.dumps({'banks':digests}))
    assert audit.banks(tmp_path)['NIH']['nominee']=='b'
    (tmp_path/'Xvir_bank.json').write_text(json.dumps({'methods':['b','a'],'nominee':'a'}))
    with pytest.raises(ValueError,match='digest'):
        audit.banks(tmp_path)
    digests['Xvir'] = hashlib.sha256((tmp_path/'Xvir_bank.json').read_bytes()).hexdigest()
    (tmp_path/'authorized.json').write_text(json.dumps({'banks':digests}))
    with pytest.raises(ValueError,match='method'):
        audit.banks(tmp_path)
