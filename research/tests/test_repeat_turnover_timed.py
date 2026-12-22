import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_timed import (
    summarize_genes,
    features,
    fit_transport,
    choose_weight,
)


def test_gene_collapse_and_role_isolation():
    z = dict(
        ids=np.array(["a1", "a2", "b"]),
        gene=np.array(["A", "A", "B"]),
        group=np.array(["A", "A", "B"]),
        early=np.array([[0.9, np.nan], [0.8, 0.7], [0.6, 0.6]]),
        anchor=np.array([True, True, False]),
        late_cal=np.array([[0.3, np.nan], [0.5, 0.4], [np.nan, np.nan]]),
    )
    d = summarize_genes(z, 6)
    assert list(d["gene"]) == ["A", "B"]
    np.testing.assert_allclose(d["early"][0], [0.85, 0.7])
    with pytest.raises(ValueError):
        summarize_genes({**z, "anchor": np.array([True, False, False])}, 6)
    with pytest.raises(ValueError):
        summarize_genes({**z, "late_cal": np.zeros((3, 2))}, 6)


def test_timing_and_absent_transfer():
    n = 40
    q = np.linspace(0.3, 0.95, n)
    anchor = np.arange(n) < 25
    d = dict(
        gene=np.array([str(i) for i in range(n)]),
        early=q[:, None],
        time=7,
        anchor=anchor,
        late=np.where(anchor, q ** (24 / 7), np.nan),
    )
    reference = {
        **d,
        "gene": np.array(["other" + str(i) for i in range(n)]),
        "late": q * 0.8,
    }
    plain, projection = features(d, {"d": reference})
    np.testing.assert_allclose(plain[:, 4], q ** (24 / 7))
    out = fit_transport(plain, projection, d["late"], anchor, ~anchor)
    assert all(v.shape == (15,) and np.isfinite(v).all() for v in out.values())
    assert max(abs(out["single_rate"] - q[~anchor] ** (24 / 7))) < 1e-10


def test_weight_only_from_permitted_paired_forecasts():
    truth = np.arange(20) / 25
    assert choose_weight(truth, truth + 0.2, truth) < 0.5
    assert choose_weight(truth, truth, truth + 0.2) > 0.5


def test_known_time_background_and_pool_mixture_match_prior_fourfold_rule():
    from repeat_turnover_controls import offset, beta_mixture
    from repeat_turnover_timed import physical_controls

    q = np.linspace(0.15, 0.95, 35)
    fit = np.arange(35) < 21
    b = physical_controls(q, q**4, fit, ~fit, 6)
    np.testing.assert_allclose(b["kinetic/5pct_background"], offset(q[~fit], 0.05))
    np.testing.assert_allclose(b["kinetic/mixture8"], beta_mixture(q[~fit], 8))
