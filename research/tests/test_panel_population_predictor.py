import numpy as np
import pytest

from scripts import panel_population_predictor as cli


def test_rejects_embedded_targets_or_cache_mismatch_before_loading(tmp_path):
    source = tmp_path/'sample.npz'
    packet = dict(x=np.ones((128,20)), y=np.ones((128,7)),query=np.ones((768,20)))
    np.savez(source,**packet,observed=np.ones((768,7)))
    with pytest.raises(ValueError,match='masked'):
        cli.predict(tmp_path,source)
    np.savez(source,**packet)
    cache = tmp_path/'cache.npz'
    np.savez(cache,source='stale',ids=np.arange(768),cdf=np.zeros((768,7,64)))
    with pytest.raises(ValueError,match='Kumo'):
        cli.predict(tmp_path,source,cache)


def test_same_correction_and_complete_roster_for_one_packet():
    rng = np.random.default_rng(1284)
    shape = (12,7,64)
    existing = {k:np.sort(rng.random(shape).astype('f'),-1)
                for k in ('consensus','depth_corrected','kumo')}
    previous = {k:np.sort(rng.random(shape).astype('f'),-1) for k in
                ('stable','stable_bag','spectrum','spectrum_bag','context','short_context','large_mean')}
    sample = dict(x=rng.poisson(5,size=(128,20)),query=rng.poisson(4,size=(12,20)))
    noise = rng.normal(size=(128,7,64))
    base,terms = cli.columns({**existing,**previous},sample,noise)
    weights = {k:0. for k in terms}
    weights['local_bias'] = .03
    answer = cli.apply(existing,sample,previous,noise,weights)
    assert list(answer)[-1]=='population'
    np.testing.assert_array_equal(answer['population'],cli.corrected(base,terms,weights))
    assert np.all(np.diff(answer['population'],axis=-1)>=0)
