import numpy as np
import pytest

from scripts.repeat_surface_specialist import additions, expand_scores, conventional
from scripts.repeat_surface_confirmation import ordered_loss, order
from scripts.repeat_surface_score import GRID, WIDTHS


def test_new_score_columns_match_direct_forecasts_with_nominee_excluded():
    rng = np.random.default_rng(42)
    cdf = np.sort(rng.random((4, 9, 7, len(WIDTHS)), dtype='f'), axis=-1)
    y = rng.integers(30, size=(9, 7))
    names = ['a', 'b', 'nominee']
    old = dict(methods=order(names), scores=[ordered_loss(cdf[:3], y)])
    extras = np.stack([additions(cdf[:3], cdf[3], y)])
    labels, scores = expand_scores(names, extras, old, 'nominee')
    assert labels == ['a', 'b', 'a+b', 'cytovi', 'cytovi+a', 'cytovi+b', 'nominee']
    specialist = cdf[3].astype(float)
    direct = [specialist, .5*(specialist+cdf[0]), .5*(specialist+cdf[1])]
    observed = y[..., None] <= GRID[:-1]
    expected = [(((model-observed)**2) @ WIDTHS).mean() for model in direct]
    np.testing.assert_allclose(scores[0, 3:6], expected, atol=1e-12, rtol=0.)
    assert scores[0, -1] == old['scores'][0][-1]
    with pytest.raises(ValueError):
        expand_scores(names, extras, old, 'a')


def test_reference_subset_omits_every_pair_containing_a_project_forecast():
    names = ['a', 'b', 'network', 'candidate']
    methods = order(names)
    entries = methods[:-1]+['cytovi','cytovi+a','cytovi+b','cytovi+network',methods[-1]]
    scores = np.arange(2*len(entries)).reshape(2, -1)
    columns, selected = conventional(entries, scores, {'a','b','cytovi'})
    assert columns == ['a','b','a+b','cytovi','cytovi+a','cytovi+b','candidate']
    np.testing.assert_array_equal(selected, scores[:,[0,1,3,6,7,8,10]])
