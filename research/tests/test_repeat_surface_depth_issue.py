import numpy as np
import pytest

from scripts.repeat_surface_depth_issue import pooled, predictions
from scripts.repeat_surface_fusion_lean import REQUIRED
from scripts.repeat_surface_score import WIDTHS


def test_equal_lab_weight_and_eligible_sources():
    one = np.ones((3, 5, 5))
    two = np.zeros((2, 5, 5))
    combined = pooled({'FredHutch': one, 'Novartis': two})
    np.testing.assert_equal(combined, np.full((5, 5), .5))
    with pytest.raises(ValueError):
        pooled({'Cambridge': one, 'Novartis': two})


def test_three_forecasts_have_designated_order():
    rng = np.random.default_rng(42)
    fields = {name: np.sort(rng.random((8, 7, len(WIDTHS)), dtype='f'), axis=-1)
              for name in (*REQUIRED, 'adapted')}
    spec = {'shared_only': {}, 'depth_corrected': {'adapted': .7}}
    cdf = predictions(fields, rng.poisson(1, (8, 20)), spec)
    assert cdf.shape == (3, 8, 7, len(WIDTHS)) and cdf.dtype == np.float32
    np.testing.assert_array_equal(cdf[0], fields['adapted'])
    np.testing.assert_allclose(cdf[1], .5*(fields['kumo']+fields['multi']))
    np.testing.assert_allclose(cdf[2], .3*cdf[1]+.7*cdf[0], atol=1e-7)
