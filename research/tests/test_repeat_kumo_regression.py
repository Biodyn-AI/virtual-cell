import numpy as np
import pytest
from repeat_kumo_regression import summarize_quantiles


def test_uses_the_median_column_and_uniform_quantile_average():
    quantiles = np.vstack([np.arange(999), np.arange(999) ** 2]).astype(float)
    observed = summarize_quantiles(quantiles)
    np.testing.assert_array_equal(observed["median"], quantiles[:, 499])
    np.testing.assert_array_equal(observed["quantile_average"], quantiles.mean(axis=1))
    with pytest.raises(ValueError, match="999"):
        summarize_quantiles(quantiles[:, :998])
