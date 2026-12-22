import numpy as np
from scripts.repeat_population_issue import extend


def test_new_contest_preserves_original_forecasts_and_includes_context_controls():
    rng = np.random.default_rng(42)
    def cdf():
        return np.sort(rng.random((8,7,64)).astype('f'),-1)
    current = {k:cdf() for k in ('consensus','depth_corrected','kumo')}
    query = dict(x=rng.poisson(5,size=(128,20)),query=rng.poisson(5,size=(8,20)))
    previous = {k:cdf() for k in ('stable','spectrum','stable_bag','spectrum_bag','large_mean','context','short_context')}
    updated = {k:cdf() for k in previous}
    for key in ('context','short_context'):
        updated[key] = previous[key]
    from scripts.repeat_population import columns
    errors = rng.normal(size=(128,7,64))
    base,terms = columns({**current,**updated},query,errors)
    weights = {k:0. for k in terms}
    expanded = extend(current,query,previous,updated,errors,weights)
    assert list(expanded)[:len(current)]==list(current)
    assert len(expanded)==len(current)+14 and list(expanded)[-1]=='population'
    np.testing.assert_array_equal(expanded['population'],base.astype('f'))
    np.testing.assert_array_equal(expanded['stable_5'],previous['stable'])
    np.testing.assert_array_equal(expanded['stable'],updated['stable'])
