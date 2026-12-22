"""Family 212 tests on synthetic rosters, forecasts and outcomes only."""
import gzip
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pytest

from scripts import repeat_acquisition_score as scoring
from scripts.repeat_surface_score import GRID, permuted_scores


def methods():
    old = [f'f{i}' for i in range(97)]
    old[37],old[64],old[95],old[96] = 'transfer_tabicl','compact_0.001','depth_corrected','cytovi'
    names = old+['contrast','background','thinning','fixed_30','pooled_mix','ridge_mix_0.001',
                 'ridge_mix_0.005','new_mean','consensus','stable_5','stable_bag_5','spectrum_5',
                 'spectrum_bag_5','large_mean_5','stable','stable_bag','spectrum','spectrum_bag',
                 'context','short_context','large_mean','starting_mean','population','extra','antibody']
    pairs = [a+'+'+b for a,b in combinations(old,2) if (a,b)!=('compact_0.001','depth_corrected')]
    return names,dict(singles=old,second_weight=dict(zip(pairs,np.linspace(0,1,len(pairs)),strict=True)))


def test_sealed_prefix_and_new_rivals():
    names,spec = methods()
    scoring.check_names(names,spec)
    scoring.check_names(names[:-2]+['antibody'],spec)
    for i,wrong in [(0,'unknown'),(110,'model'),(119,'missing'),(120,'population'),
                    (120,'uk:variant'),(120,'a+b'),(121,'other')]:
        with pytest.raises(ValueError):
            scoring.check_names(names[:i]+[wrong]+names[i+1:],spec)


def test_participants_and_descriptive_gate(tmp_path):
    folder = tmp_path/'calibration'
    folder.mkdir()
    def register(site,n):
        donors = {f'{site}-{i:03d}':dict(pool=f'p{i}',trial=i in (3,7)) for i in reversed(range(n))}
        for token in donors:
            (folder/(token+'.npz')).touch()
        return donors
    def load(site,donors):
        (tmp_path/(site+'.json')).write_text(json.dumps(dict(site=site,donors=donors)))
        return scoring.participants(tmp_path,site,donors)
    with pytest.raises(ValueError):
        load('Chongqing',register('Chongqing',14))
    _,_,sets = load('Chongqing',register('Chongqing',15))
    assert list(sets)==['Chongqing'] and list(sets['Chongqing'])==list(range(15))
    donors = register('HCC',16)
    paths,pools,sets = load('HCC',donors)
    assert paths[3].stem=='HCC-003' and pools[7]=='p7'
    assert list(sets['HCC'])==[3,7] and list(sets['HCC_all'])==list(range(16))
    for value in (False,1,'true',None):
        donors['HCC-003']['trial'] = value
        with pytest.raises(ValueError):
            load('HCC',donors)
    donors['HCC-003'].update(trial=True,pool='p7')
    with pytest.raises(ValueError):
        load('HCC',donors)


def test_sealed_forecast_and_query_validation(tmp_path):
    for folder in ('calibration','final','outcomes'):
        (tmp_path/folder).mkdir()
    path = tmp_path/'calibration'/'HCC-000.npz'
    ids = np.arange(768)
    np.savez(path,ids=ids)
    cdf = np.full((1,768,7,64),.25,dtype=np.float32)
    bank = dict(methods=['antibody'],entries={path.stem:sha256(cdf.tobytes()).hexdigest()})
    np.savez(tmp_path/'final'/path.name,ids=ids,cdf=cdf,names=bank['methods'],
             source=sha256(path.read_bytes()).hexdigest())
    y = np.zeros((768,7),dtype=int)
    output = tmp_path/'outcomes'/path.name
    np.savez(output,ids=ids,y=y)
    stored,counts = scoring.read_panel(tmp_path,path,bank)
    np.testing.assert_array_equal(stored,cdf)
    np.testing.assert_array_equal(counts,y)
    for wrong in (y-1,y.astype(float),y[:,:-1]):
        np.savez(output,ids=ids,y=wrong)
        with pytest.raises(ValueError):
            scoring.read_panel(tmp_path,path,bank)
    np.savez(output,ids=ids[::-1],y=y)
    with pytest.raises(AssertionError):
        scoring.read_panel(tmp_path,path,bank)


def test_subsets_reuse_losses_and_reseed_assignment_in_sorted_order(tmp_path):
    names,spec = methods()
    rng = np.random.default_rng(42)
    paths = [tmp_path/f'HCC-{i}.npz' for i in range(3)]
    panels = {path:(np.sort(rng.random((len(names),3,7,64),dtype=np.float32),axis=-1),
                    rng.integers(0,55,(3,7))) for path in paths}
    groups = {'HCC':[0,2],'HCC_all':[0,1,2]}
    sites = scoring.measure(paths,['p0','p1','p2'],groups,names,spec,panels.__getitem__,
                            draws=32,marker_draws=16)
    prior = list(spec['second_weight'])
    expected = names[:-1]+['+'.join(p) for p in combinations(names[:-1],2)]+['uk:'+k for k in prior]+['antibody']
    for site,indices in groups.items():
        study = sites[site]
        assert study['methods']==expected and study['donors']==[paths[i].stem for i in indices]
        assert study['pools']==[f'p{i}' for i in indices]
        assert study['primary']['competitors']==12036 and study['primary']['draws']==32
        assert study['unweighted']['competitors']==7381 and study['single']['competitors']==121
        assert study['conventional']['competitors']==780
        assert len(study['median_singles']['every_fixed_rival'])==121
        assert study['by_marker']['CD4']['draws']==16
        gen = np.random.default_rng(20261214212)
        for i,row in zip(indices,study['shuffle_scores'],strict=True):
            cdf,y = panels[paths[i]]
            np.testing.assert_array_equal(row,permuted_scores(cdf[-1],y,gen))
    for key in ('scores','marker_scores','median_errors','grid_overflow'):
        np.testing.assert_array_equal(sites['HCC'][key],np.asarray(sites['HCC_all'][key])[[0,2]])
    cdf,y = panels[paths[0]]
    i,j = np.array([[names.index(k) for k in pair.split('+')] for pair in prior]).T
    w = np.array(list(spec['second_weight'].values()))[:,None,None]
    mixed = (1-w)*cdf[i,:,0]+w*cdf[j,:,0]
    direct = (((mixed-(y[:,0,None]<=GRID[:-1]))**2)@np.diff(np.log1p(GRID))).mean(1)
    np.testing.assert_allclose(sites['HCC']['marker_scores'][0][0][-4656:-1],direct,rtol=0,atol=2e-14)
    stats = sites['HCC']['primary']
    assert stats['seed']==212 and stats['serial_alpha']==.05/(212*213)
    counts = np.random.default_rng(212).multinomial(2,[.5,.5],32)
    losses = counts@np.asarray(sites['HCC']['scores'])/2
    gains = losses[:,:-1].min(1)-losses[:,-1]
    np.testing.assert_allclose(stats['interval97_5'],np.quantile(gains,[.0125,.9875]),atol=1.e-15)


def test_report_roles_and_immutable_csv(tmp_path):
    stats = scoring.compare(np.array([[.4,.3],[.6,.2]]),['x','antibody'],32)
    entry = dict.fromkeys(('primary','unweighted','single','conventional','median_singles','assignment'),stats)
    entry['by_marker'] = dict.fromkeys(scoring.TARGETS,stats)
    sites = {k:dict(entry,donors=list(range(n))) for k,n in [('Chongqing',15),('HCC',14),('HCC_all',16)]}
    report = scoring.report(sites,{}, {})
    assert report['primary_sites']==['Chongqing','HCC'] and report['secondary_sites']==['HCC_all']
    assert not report['claim_eligible_by_size']
    dest = tmp_path/'score.json.gz'
    scoring.save(report,dest)
    scoring.save(json.loads(gzip.decompress(dest.read_bytes())),dest)
    assert len((tmp_path/'score.csv').read_text().splitlines())==40
    sites['HCC']['donors'].append(14)
    updated = scoring.report(sites,{}, {})
    assert updated['claim_eligible_by_size']
    with pytest.raises(ValueError):
        scoring.save(updated,dest)
