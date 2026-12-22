"""Small synthetic historical panels, no released assays or model files."""
import numpy as np
import pytest
from scipy.stats import rankdata

from scripts import repeat_sparse_forest as forest
from scripts.repeat_sparse_learning import PREDICT, SEEN
from scripts.repeat_surface_network import GRID


def histories():
    rng = np.random.default_rng(42)
    sources = ['P1_a','Cambridge-a','FredHutch-a','NIH-a','Novartis-a','Oxford-a','Xvir-a','Oxford-b']
    panels = {}
    for i,name in enumerate(sources):
        n = 1024 if name=='Oxford-b' else 256
        array = rng.poisson(1+i,(n,27))
        array[:,PREDICT[0]] = 5*array[:,SEEN[0]]
        panels[name] = array
    return panels


def sample():
    rng = np.random.default_rng(112)
    return dict(x=rng.poisson(3,(128,7)),query=rng.poisson(3,(768,7)),y=rng.poisson(5,(128,6)))


def test_weighted_splits_and_leaves_include_each_historical_source():
    panels = histories()
    x,y,weight,train,split_weight = forest.prepare(panels)
    assert x.shape==(2816,7) and y.shape==(2816,6)
    assert len(set(train))==len(train)==2304
    start = 0
    for name in sorted(panels):
        rows = panels[name]
        count = len(rows)
        expected = 1/7 if not name.startswith('Oxford-') else (1 if name=='Oxford-a' else 2)/21
        take = (train>=start)&(train<start+count)
        assert take.sum()==min(count,512)
        assert split_weight[take].sum()==pytest.approx(expected)
        assert weight[start:start+count].sum()==pytest.approx(expected)
        ranks = (rankdata(rows[:,SEEN+PREDICT],axis=0)-.5)/count
        np.testing.assert_array_equal(x[start:start+count],ranks[:,:7].astype('float32'))
        np.testing.assert_allclose(y[start:start+count],ranks[:,7:])
        start += count


def test_direct_transport_matches_explicit_weighted_leaf_forecasts_and_order():
    panels = histories()
    trained = forest.fit_panels(panels,trees=5)
    packet = sample()
    forecasts = forest.predict(trained,packet)
    assert list(forecasts)==['history_forest','history_recalibrated']
    for cdf in forecasts.values():
        assert cdf.shape==(768,6,64) and cdf.dtype==np.float32
        assert np.isfinite(cdf).all() and cdf.min()>=0 and cdf.max()<=1 and np.diff(cdf).min()>=0
    x,y,w,_,_ = forest.prepare(panels)
    future = (rankdata(np.vstack((packet['x'],packet['query'])),axis=0)-.5)/896
    labels = np.sort(packet['y'],axis=0)[np.floor(128*y).astype(int),np.arange(6)]
    for i in [0,57,767]:
        direct = []
        for estimator,_,_ in trained:
            same = estimator.apply(x)==estimator.apply(future[[128+i]])[0]
            direct.append(np.average(labels[same,:,None]<=GRID[:-1],axis=0,weights=w[same]))
        np.testing.assert_allclose(forecasts['history_forest'][i],np.mean(direct,axis=0),atol=1.e-7)
    perm = np.random.default_rng(91).permutation(768)
    reordered = forest.predict(trained,dict(packet,query=packet['query'][perm]))
    for k in forecasts:
        np.testing.assert_array_equal(reordered[k],forecasts[k][perm])


def test_recalibration_preserves_local_marginals_with_ties_and_all_zero_targets():
    panels = histories()
    fitted = forest.fit_panels(panels,trees=4)
    packet = sample()
    packet['y'][:,0] = 0
    packet['y'][:,1] = 5000
    packet['y'][:,2] = np.repeat([0,5],64)
    x = np.vstack((packet['x'],packet['query']))
    ranks = forest.rank_cdf(fitted,x)
    raw,calibrated = forest.transport(ranks,packet['y'])
    assert raw.shape==calibrated.shape==(896,6,64)
    np.testing.assert_allclose(calibrated.mean(0),(packet['y'][...,None]<=GRID[:-1]).mean(0),atol=1.e-12)
    assert (calibrated[:,0]==1).all() and (calibrated[:,1]==0).all()
    forecasts = forest.predict(fitted,packet)
    for array,all_rows in zip(forecasts.values(),[raw,calibrated],strict=True):
        np.testing.assert_array_equal(array,all_rows[128:].astype(np.float32))


def test_deterministic_training_ignores_auxiliary_features_and_rejects_bad_packets():
    panels = histories()
    fitted = forest.fit_panels(panels,trees=3)
    packet = sample()
    original = forest.predict(fitted,packet)
    unused = sorted(set(range(27))-set(SEEN+PREDICT))
    for arr in panels.values():
        arr[:,unused] = 333
    updated = forest.fit_panels(dict(reversed(list(panels.items()))),trees=3)
    replay = forest.predict(updated,packet)
    for k in original:
        np.testing.assert_array_equal(original[k],replay[k])
    for change in (dict(x=packet['x'][:,:5]),dict(query=packet['query'][:5]),
                   dict(y=packet['y']-100),dict(y=np.full((128,6),np.nan))):
        with pytest.raises(ValueError):
            forest.predict(fitted,dict(packet,**change))


def test_production_fit_requires_all_registered_panels(tmp_path,monkeypatch):
    def loader(path,sites):
        assert path==tmp_path and sites==7
        return histories()
    monkeypatch.setattr(forest,'training_panels',loader)
    with pytest.raises(ValueError):
        forest.fit(tmp_path)
