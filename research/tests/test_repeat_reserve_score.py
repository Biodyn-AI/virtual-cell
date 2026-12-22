"""Family 211 tests using generated forecasts, participant IDs, and labels only."""
import gzip
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pytest

from scripts import repeat_reserve_score as scoring


def synthetic_methods():
    old = [f'f{i}' for i in range(97)]
    old[37],old[64],old[95],old[96] = 'transfer_tabicl','compact_0.001','depth_corrected','cytovi'
    names = old+['contrast','background','thinning','fixed_30','pooled_mix',
                 'ridge_mix_0.001','ridge_mix_0.005','new_mean','consensus','new_a','new_b','population']
    pairs = [a+'+'+b for a,b in combinations(old,2) if (a,b)!=('compact_0.001','depth_corrected')]
    fractions = dict(zip(pairs,np.linspace(0,1,len(pairs)),strict=True))
    return names,dict(singles=old,second_weight=fractions)


def test_all_uk_scores_by_marker_match_explicit_mixtures_and_bank_order():
    names,spec = synthetic_methods()
    rng = np.random.default_rng(42)
    cdf = np.sort(rng.random((len(names),2,3,64)),axis=-1).astype('float32')
    y = np.array([[0,1,2050],[42,50,100]])
    base = np.array([scoring.ordered_loss(cdf[:,:,k:k+1],y[:,k:k+1]) for k in range(3)])
    methods,expanded = scoring.extend(names,base[None],spec)
    pairs = [a+'+'+b for a,b in combinations(names[:-1],2)]
    expected = names[:-1]+pairs+['uk:'+key for key in spec['second_weight']]+['population']
    assert methods==expected and len(methods)==108+5778+4655+1
    assert 'consensus+new_b' in methods and 'uk:compact_0.001+depth_corrected' not in methods
    np.testing.assert_array_equal(expanded[0,:,:-4656],base[:,:-1])
    np.testing.assert_array_equal(expanded[0,:,-1],base[:,-1])
    indices = [[names.index(name) for name in key.split('+')] for key in spec['second_weight']]
    i,j = np.array(indices).T
    w = np.array(list(spec['second_weight'].values()))[:,None,None,None]
    mixture = (1-w)*cdf[i]+w*cdf[j]
    squared = (mixture-(y[...,None]<=scoring.GRID[:-1]))**2
    direct = (squared@np.diff(np.log1p(scoring.GRID))).mean(1)
    np.testing.assert_allclose(expanded[0,:,-4656:-1],direct.T,atol=2e-14,rtol=0.)
    with pytest.raises(ValueError):
        scoring.extend(names[:105]+['other']+names[106:],base[None],spec)
    base[0,len(names)-1] = 100.
    with pytest.raises(ValueError):
        scoring.extend(names,base[None],spec)


def test_primary_keeps_all_rivals_and_reselects_in_211_draws():
    methods = ['first','second','uk:third','population']
    loss = np.array([[.4,.15,.3,.2],[.6,.8,.42,.3],[.2,.7,.5,.5]])
    stats = scoring.compare(loss,methods,1024,True)
    counts = np.random.default_rng(211).multinomial(3,[1/3]*3,1024)
    gains = (counts@loss[:,:-1]).min(1)/3-counts@loss[:,-1]/3
    assert stats['seed']==211 and stats['serial_alpha']==.05/(211*212)
    assert set(stats['every_fixed_rival'])==set(methods[:-1])
    np.testing.assert_allclose(stats['interval97_5'],np.quantile(gains,[.0125,.9875]),atol=1.e-15)


def manifest(root,site,n):
    donors = {f'{site}-{i:016x}':dict(pool=str(i)) for i in range(n)}
    folder = root/'calibration'
    folder.mkdir(exist_ok=True)
    for token in donors:
        (folder/(token+'.npz')).touch()
    (root/(site+'.json')).write_text(json.dumps(dict(site=site,donors=donors)))
    return donors


def test_rejects_small_rosters_and_repeated_or_unknown_pools(tmp_path):
    site = 'Newcastle'
    donors = manifest(tmp_path,site,14)
    with pytest.raises(ValueError):
        scoring.participants(tmp_path,site,donors)
    donors = manifest(tmp_path,site,15)
    files,pools = scoring.participants(tmp_path,site,donors)
    assert len(files)==len(set(pools))==15
    for invalid in ('1','',None):
        donors[files[0].stem]['pool'] = invalid
        (tmp_path/(site+'.json')).write_text(json.dumps(dict(site=site,donors=donors)))
        with pytest.raises(ValueError):
            scoring.participants(tmp_path,site,donors)


def test_two_site_report_and_unchangeable_outputs(tmp_path,monkeypatch):
    names,spec = synthetic_methods()
    weights = tmp_path/'weights.json'
    weights.write_text(json.dumps(spec))
    monkeypatch.setattr(scoring,'FROZEN',weights)
    monkeypatch.setattr(scoring,'FROZEN_HASH',sha256(weights.read_bytes()).hexdigest())
    monkeypatch.setattr(scoring,'CELLS',3)
    rng = np.random.default_rng(4)
    ids = np.arange(3)
    (tmp_path/'outcomes').mkdir()
    seals = {}
    for site,n in [('MGB',16),('Newcastle',15)]:
        donors = manifest(tmp_path,site,n)
        for key in donors:
            np.savez(tmp_path/'outcomes'/(key+'.npz'),ids=ids,y=rng.integers(0,22,size=(3,7)))
        bank = dict(methods=names,entries={k:'synthetic' for k in donors},nominee='population')
        raw = json.dumps(bank).encode()
        (tmp_path/(site+'_bank.json')).write_bytes(raw)
        seals[site] = sha256(raw).hexdigest()
    (tmp_path/'authorized.json').write_text(json.dumps(dict(banks=seals)))
    issued = ''.join(v+'  '+k+'_bank.json\n' for k,v in seals.items()).encode()
    (tmp_path/'issued.sha256').write_bytes(issued)
    (tmp_path/'issued.json').write_text(json.dumps(dict(release=sha256(issued).hexdigest())))
    def small_forecast(root,path,bank):
        return ids,np.sort(rng.random((len(names),3,7,64),dtype=np.float32),axis=-1)
    monkeypatch.setattr(scoring,'load_forecast',small_forecast)
    original = scoring.compare
    def fast_compare(scores,methods,draws=65536,detailed=False):
        assert len(methods)==scores.shape[1] and methods[-1]=='population'
        tiny = original(scores[:,[0,-1]],[methods[0],methods[-1]],64)
        tiny.update(competitors=len(methods)-1,draws=draws,detailed=detailed)
        return tiny
    monkeypatch.setattr(scoring,'compare',fast_compare)
    report = scoring.score(tmp_path)
    assert report['protocol']==211 and report['coefficients_sha256']==scoring.FROZEN_HASH
    for site,n in [('MGB',16),('Newcastle',15)]:
        item = report['sites'][site]
        assert item['primary']['competitors']==10541 and item['primary']['detailed']
        assert item['unweighted']['competitors']==5886 and item['single']['competitors']==108
        assert item['conventional']['competitors']==780 and item['median_singles']['detailed']
        assert item['assignment']['draws']==65536 and 'technical_groups' not in item
        assert item['by_marker']['CD4']['draws']==8192
        assert np.shape(item['shuffle_scores'])==(n,1000)
        markers = item.pop('marker_scores')
        assert np.shape(markers)==(n,7,10542)
        np.testing.assert_allclose(np.mean(markers,axis=1),item.pop('scores'))
    dest = tmp_path/'score.json.gz'
    scoring.save(report,dest)
    scoring.save(report,dest)
    assert json.loads(gzip.decompress(dest.read_bytes()))==report
    scoring.save(json.loads(gzip.decompress(dest.read_bytes())),dest)
    csv_path = tmp_path/'score.csv'
    assert 'passes_5pct_lower_97_5' in csv_path.read_text() and len(csv_path.read_text().splitlines())==27
    with pytest.raises(ValueError):
        scoring.save(dict(report,protocol=12),dest)
    csv_path.write_text('unrelated')
    with pytest.raises(ValueError):
        scoring.save(report,dest)
    assert csv_path.read_text()=='unrelated'
    (tmp_path/'MGB_bank.json').write_bytes(b'{}')
    with pytest.raises((ValueError,AssertionError)):
        scoring.score(tmp_path)
