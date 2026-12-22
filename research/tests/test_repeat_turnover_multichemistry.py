import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_multichemistry import (
    beta_projection,
    fit_kinetic,
    normalize_source,
)


def test_beta_mixture_reduces_to_single_rate_at_large_concentration_and_preserves_endpoints():
    q = np.array([0.0, 0.2, 0.7, 1.0])
    ratio = 24 / 7.5
    finite = beta_projection(q, ratio, 8)
    np.testing.assert_array_less(q[1:-1] ** ratio, finite[1:-1])
    np.testing.assert_array_less(finite[1:-1], q[1:-1])
    np.testing.assert_allclose(beta_projection(q, ratio, np.inf), q**ratio)
    assert finite[0] == 0 and finite[-1] == 1


def test_native_kinetics_ignores_all_held_out_numeric_labels_even_if_passed():
    q = np.linspace(0.25, 0.97, 40)
    y = q**4
    a = np.arange(40) % 2 == 0
    p, _ = fit_kinetic(q, y, a, 6.0)
    y[~a] = 0.995
    z, _ = fit_kinetic(q, y, a, 6.0)
    np.testing.assert_allclose(p, z)


def test_native_input_guard_rejects_mixed_gene_case_and_exposed_query():
    native = dict(
        ids=np.array(["WT1", "Wt1"]),
        anchor=np.array([True, False]),
        early=np.array([[0.9], [0.7]]),
        hours=np.array([6.0]),
        physical=np.array(["rep1"]),
        late_cal=np.array([[0.5], [np.nan]]),
    )
    with pytest.raises(ValueError, match="identit"):
        normalize_source(native)
    native["ids"] = np.array(["A", "B"])
    native["late_cal"][1, 0] = 0.4
    with pytest.raises(ValueError, match="held"):
        normalize_source(native)
