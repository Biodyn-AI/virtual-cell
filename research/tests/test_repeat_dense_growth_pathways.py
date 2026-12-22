import numpy as np
from repeat_dense_growth_pathways import blocked


def test_reselects_the_best_available_rival_within_pathway_resamples():
    # A and B have opposing single-pathway advantages; selecting a fixed rival
    # globally would create a spurious gain distribution.
    scores = np.array([[1.0, 0.0, 4.0], [1.0, 4.0, 0.0]])
    out = blocked(
        scores, np.array(["p1", "p2"]), ["nom", "a", "b"], "nom", seed=1, draws=2048
    )
    assert out["full"]["gain"] == 1.0
    assert out["ci95"][0] == -1.0
    assert {r["best"] for r in out["leave_pathway_out"].values()} == {"a", "b"}


def test_keeps_partial_methods_only_if_they_cover_every_registered_primary_group():
    from repeat_dense_growth_pathways import complete_on_site

    names, values = complete_on_site(
        ["d", "c", "a", "b"],
        ["full_on_site", "short"],
        np.array([[np.nan, 7, 2, 4], [8, 3, 5, np.nan]]),
        ["a", "b", "c", "d"],
        {"a", "b"},
    )
    assert names == ["full_on_site"]
    assert np.array_equal(values[0], [2, 4, 7, np.nan], equal_nan=True)
