"""Numerical checks on synthetic donors only. No released panel scores are read."""
from itertools import combinations

import numpy as np
import pytest

from scripts import repeat_panel_pair_stress as stress


HISTORY = [f'm{i}' for i in range(64)]+['compact_0.001']+[f'm{i}' for i in range(65,95)]+['depth_corrected','cytovi']
FRESH = ['contrast','background','thinning','fixed_30','pooled_mix','ridge_mix_0.001','ridge_mix_0.005','new_mean']


def score(names,forecasts,truth):
    # Directly score every equal mixture, independently of the quadratic shortcut.
    columns = dict(zip(names,forecasts.T))
    columns.update({a+'+'+b:(columns[a]+columns[b])/2 for a,b in combinations(names,2)})
    return {k:(f-truth)**2 for k,f in columns.items()}


def training():
    old,extra = {},{}
    for site,n,target in [('Cambridge',3,.1),('Oxford',7,.6)]:
        names = HISTORY
        forecasts = np.tile(np.linspace(0,1,97),(n,1))
        forecasts[:,2] = forecasts[:,1]
        loss = score(names,forecasts,np.full(n,target))
        donors = [f'{site}/{i}' for i in range(n)]
        record = old[site] = dict(donors=donors)
        for prefix,nominee in [('',names[95]),('previous_',names[64])]:
            labels = [k for k in loss if 'cytovi' not in k and nominee not in k.split('+')]+[nominee]
            record[prefix+'methods'] = labels
            record[prefix+'scores'] = np.column_stack([loss[k] for k in labels])
        added = ['cytovi']+['cytovi+'+k for k in names[:-1]]
        values = [loss['cytovi']]+[loss[k+'+cytovi'] for k in names[:-1]]
        extra[site] = dict(donors=donors.copy(),added=added,additional_scores=np.column_stack(values))
    return old,extra


def test_pooling_fits_valid_pairs_with_equal_laboratory_weight():
    spec = stress.fit(*training())
    assert spec['singles']==HISTORY
    weights = spec['second_weight']
    assert len(weights)==4655
    assert 'compact_0.001+depth_corrected' not in weights
    assert weights['m0+cytovi']==pytest.approx(.35)
    assert weights['m1+m2']==.5
    assert weights['m0+m1']==1. and weights['depth_corrected+cytovi']==0.
    assert weights['m0+depth_corrected']==pytest.approx(.35*96/95)


def test_reconstructed_losses_agree_with_all_explicit_blends():
    spec = stress.fit(*training())
    rng = np.random.default_rng(42)
    donors = 5
    names = HISTORY+FRESH
    forecasts,truth = rng.random((donors,105)),rng.random(donors)
    direct = score(names,forecasts,truth)
    direct['consensus'] = (rng.random(donors)-truth)**2
    primary = np.column_stack(list(direct.values()))
    methods = list(direct)
    added,loss = stress.reconstruct(methods,primary,spec)
    assert len(methods)==5566 and loss.shape==(donors,4655)
    assert len(set(methods+added))==10221
    for name,row in zip(added,loss.T,strict=True):
        pair = name.removeprefix('uk:')
        a,b = pair.split('+')
        w = spec['second_weight'][pair]
        mixture = (1-w)*forecasts[:,names.index(a)]+w*forecasts[:,names.index(b)]
        np.testing.assert_allclose(row,(mixture-truth)**2,rtol=0.,atol=2e-15)
    with pytest.raises(ValueError):
        stress.reconstruct([*methods[:-2],methods[0],methods[-1]],primary,spec)
    altered = primary.copy()
    altered[:,105] = 4.
    with pytest.raises(ValueError):
        stress.reconstruct(methods,altered,spec)


def test_history_alignment_rejected():
    old,extra = training()
    extra['Oxford']['donors'].reverse()
    with pytest.raises(ValueError):
        stress.fit(old,extra)


def test_synthetic_two_site_reselection_and_compressed_report(tmp_path,monkeypatch):
    """Check all columns end to end using a short resampling loop on artificial donors."""
    import gzip
    from hashlib import sha256
    import json
    rng = np.random.default_rng(42)
    spec = stress.fit(*training())
    spec['protocol'] = 210
    path = tmp_path/'uk.json'
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(stress,'FROZEN',path)
    monkeypatch.setattr(stress,'FROZEN_HASH',sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(stress,'UK',spec['donors'])
    primary = dict(protocol=210,nominee='consensus',sites={})
    for site,n in stress.SITES.items():
        truth = rng.random(n)
        direct = score(HISTORY+FRESH,rng.random((n,105)),truth)
        direct['consensus'] = (rng.random(n)-truth)**2
        scores = np.column_stack(list(direct.values()))
        mean = scores.mean(0)
        ref = dict(seed=210,draws=65536,competitors=5565,loss=mean[-1],gain=mean[:-1].min()-mean[-1])
        primary['sites'][site] = dict(donors=list(range(n)),scores=scores.tolist(),
                                      methods=list(direct),primary=ref)
    source,output = tmp_path/'primary.json.gz',tmp_path/'stress.json.gz'
    source.write_bytes(gzip.compress(json.dumps(primary).encode()))
    compare = stress.compare
    def shortened(scores,methods,draws,detailed):
        assert len(methods)==10221 and methods[-1]=='consensus' and detailed and draws==65536
        return compare(scores,methods,draws=64,detailed=True)
    monkeypatch.setattr(stress,'compare',shortened)
    stress.run(source,output)
    report = json.loads(gzip.decompress(output.read_bytes()))
    assert report['primary_sha256']==sha256(source.read_bytes()).hexdigest()
    for site,item in report['sites'].items():
        expanded = item['expanded']
        assert len(expanded['every_fixed_rival'])==expanded['competitors']==10220
        old = np.asarray(primary['sites'][site]['scores'])
        rival_losses = np.c_[old[:,:-1],item['additional_scores']]
        n = len(old)
        counts = np.random.default_rng(210).multinomial(n,[1/n]*n,64)
        gains = (counts@rival_losses).min(1)/n-counts@old[:,-1]/n
        np.testing.assert_allclose(expanded['interval97_5'],np.quantile(gains,[.0125,.9875]))
        assert expanded['gain']==pytest.approx(rival_losses.mean(0).min()-old[:,-1].mean())
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='coefficients'):
        stress.run(source,output)
