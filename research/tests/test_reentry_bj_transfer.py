from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_cross_gene_regression_recovers_a_linear_mapping_without_intercept():
    from reentry_bj_transfer import donor_regression

    features = np.array([[0., 1.], [1., 0.], [2., -1.]])
    coeff = np.array([[.5, 1.], [2., -1.]])
    np.testing.assert_allclose(donor_regression(features, features @ coeff, 0.), coeff)


def test_series_design_requires_an_unambiguous_array_id(tmp_path):
    from reentry_bj_transfer import sample_design

    path = tmp_path / "samples.txt"
    path.write_text("Scan Name\tFactor Value [Time]\tFactor Value [GrowthCondition]\n"
                    "a\t2\tSerum starvation synchronization\na\t0\tunsynchronized\n")
    with pytest.raises(ValueError, match="Duplicate"):
        sample_design(path)
