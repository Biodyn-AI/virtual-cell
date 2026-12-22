import numpy as np
from scripts.repeat_panel_issue import extend
from scripts.repeat_panel_consensus import columns, MODES


def test_new_field_contains_all_networks_raw_average_and_ablations():
    rng = np.random.default_rng(42)
    query = rng.integers(30, size=(8,20))
    field = {k:np.sort(rng.random((8,7,64)).astype('f'), axis=-1)
             for k in ('adapted', 'depth_corrected', 'kumo', 'plus_dpt_0.0001', *MODES)}
    base, terms = columns(field, query)
    weights = dict.fromkeys(terms, 0)
    mixture = {'ridge_mix_0.001':field['adapted'], 'ridge_mix_0.005':field['kumo']}
    final = extend(field, query, weights, mixture, .265)
    assert list(final)[-1] == 'consensus'
    assert all(k in final for k in [*mixture, *MODES, 'fixed_30', 'new_mean'])
    np.testing.assert_allclose(final['consensus'], base, atol=1e-7)
    np.testing.assert_allclose(final['consensus'], .5*(final['new_mean']+final['fixed_30']), atol=1e-7)
    assert 'consensus' not in field
    np.testing.assert_allclose(final['pooled_mix'], .735*field['depth_corrected']+.265*field['adapted'],
                               atol=1e-7)
