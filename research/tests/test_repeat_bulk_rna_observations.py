import numpy as np
import pytest
from repeat_bulk_rna_observations import fractions, leave_one_replicate_out


def test_pooled_observation_weights_by_read_count_and_keeps_unmeasured_genes_missing():
    counts = np.array([[[1, 2], [2, 8], [0, 0]], [[0, 0], [0, 0], [0, 0]]])
    np.testing.assert_allclose(fractions(counts), [.3, np.nan], equal_nan=True)
    reference, remaining = leave_one_replicate_out(counts, 0)
    np.testing.assert_allclose(reference, [.5, np.nan], equal_nan=True)
    np.testing.assert_allclose(remaining, [.25, np.nan], equal_nan=True)
    with pytest.raises(ValueError):
        fractions(np.array([[[2, 1]]]))
