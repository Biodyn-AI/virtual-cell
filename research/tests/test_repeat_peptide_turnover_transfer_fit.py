import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_peptide_turnover_transfer_fit import (
    NOMINEE,
    linear_bank,
    local_rows,
    stack_fit,
)


def test_label_mask_checks_all_held_values_and_shared_gene_identity():
    z = {
        "ids": np.array(["A", "B", "C"]),
        "anchor": np.array([True, False, True]),
        "y": np.array([0.5, np.nan, np.nan]),
    }
    train, query = local_rows(z)
    assert train.tolist() == [0] and query.tolist() == [1]
    z["y"][1] = 0.1
    with pytest.raises(ValueError):
        local_rows(z)


def test_nomination_is_the_fixed_average_of_two_registered_fits():
    rng = np.random.default_rng(42)
    x = rng.random((55, 10))
    f = x[:, :4]
    y = (f[:, 0] + f[:, 2]) * 0.5
    p = linear_bank(x[:35], x[35:], f[:35], f[35:], y[:35])
    np.testing.assert_allclose(
        p[NOMINEE], (p["focused_ridge_8"] + p["full_ridge_32"]) / 2
    )
    assert "time_only_ridge_8" in p


def test_stack_uses_only_registered_oof_predictions_and_is_convex():
    yy = np.linspace(0.1, 0.8, 20)
    weights = stack_fit(yy, np.c_[yy, yy[::-1], np.ones(20)])
    assert weights[0] > 0.9
    assert min(weights) >= 0 and sum(weights) == pytest.approx(1.0)
