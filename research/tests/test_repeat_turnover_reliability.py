import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_reliability import atlas_ranks, forecast, optimum_weight


def toy(name="one"):
    rng = np.random.default_rng(42)
    n = 100
    a = np.linspace(0.05, 0.95, n)
    return dict(
        gene=np.array([f"G{i}" for i in range(n)]),
        early=np.clip(a[:, None] + rng.normal(0, 0.02, (n, 3)), 0, 1),
        late=a**2,
        anchor=(np.arange(n) % 2 == 0),
        support=np.full(n, 3.0),
        lab=name,
        time=6.0,
    )


def test_same_institution_is_excluded_and_query_changes_never_reach_forecast():
    a, b, c = toy(), toy(), toy("two")
    panels = {"a": a, "sensitivity": b, "other": c}
    ranks = atlas_ranks("a", panels)
    assert ranks.shape == (100, 1)
    first = forecast(a, ranks)
    a["late"][~a["anchor"]] = 0.999
    b["late"][:] = 0.001
    np.testing.assert_array_equal(ranks, atlas_ranks("a", panels))
    second = forecast(a, ranks)
    for k, v in first.items():
        np.testing.assert_allclose(v, second[k], rtol=0, atol=0)


def test_absolute_error_optimum_matches_direct_grid_and_missing_prior_falls_back():
    l = np.array([0.3, 0.7, 0.5])
    a = np.array([0.1, 0.9, 0.5])
    y = np.array([0.2, 0.8, 0.2])
    w = optimum_weight(l, a, y)
    assert np.isclose(w, 0.5)
    assert (
        abs(a + w * (l - a) - y).sum()
        <= min(abs(a + t * (l - a) - y).sum() for t in np.linspace(0, 1, 11)) + 1e-14
    )
    p = toy()
    banks = forecast(p, np.full((100, 1), np.nan))
    np.testing.assert_array_equal(banks["local/isotonic"], banks["variance_weighted"])


def test_archive_comparison_aligns_genes_and_reports_one_sided_mixture_limits():
    from repeat_turnover_reliability import archived_comparison

    fit = dict(
        ids=np.array(["A", "B"]),
        observed=np.array([0.1, 0.8]),
        names=np.array(["atlas/rank", "local/isotonic", "variance_weighted"]),
        values=np.array([[0.2, 0.3, 0.25], [0.6, 0.9, 0.75]]),
    )
    archive = dict(
        ids=np.array(["B", "A"]),
        names=np.array(["kumo_small/median", "constant"]),
        values=np.array([[0.8, 0.4], [0.1, 0.4]]),
    )
    v = archived_comparison(fit, archive)
    assert v["archived_mae"]["kumo_small/median"] == 0
    assert np.isclose(v["observations_outside_forecast_interval"], 0.5)
    assert np.isclose(v["best_possible_convex_mae_using_true_outcome"], 0.05)
