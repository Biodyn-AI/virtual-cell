import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_sparse_model import distinct_reference, sparse_sample


def test_a_peptide_cannot_supply_its_own_early_reference():
    np.testing.assert_allclose(distinct_reference([0.2, 0.4, 0.9]), [0.65, 0.55, 0.3])
    assert np.isnan(distinct_reference([0.3])[0])
    np.testing.assert_allclose(distinct_reference([0.2, 0.4, np.nan]), [0.4, 0.2, 0.3])


def test_synthetic_sparse_supply_keeps_one_distinct_peptide_per_series():
    rows = pd.DataFrame(
        {
            "gene": ["X"] * 4,
            "physical": [0, 0, 1, 1],
            "sequence": ["AAA", "BBB", "AAA", "BBB"],
            "direct": [0.2, 0.4, 0.5, 0.7],
            "envelope": [0.22, 0.42, 0.52, 0.72],
            "direct_corrected": [0.3, 0.5, 0.6, 0.8],
            "envelope_corrected": [0.25, 0.45, 0.55, 0.75],
            "log_strength": [1.0, 2.0, 2.0, 3.0],
        }
    )
    ab = sparse_sample(rows, "one_pair", True)
    ba = sparse_sample(rows.iloc[::-1], "one_pair", True)
    np.testing.assert_allclose(ab, ba, equal_nan=True)
    env = sparse_sample(rows, "envelope_only", True)
    assert np.isnan(env[:, 0]).all() and np.isfinite(env[:2, 1]).all()
    with pytest.raises(ValueError, match="stratum"):
        sparse_sample(rows, "foo", True)
