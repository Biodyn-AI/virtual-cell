import numpy as np
import pandas as pd
from repeat_rna_rate_identity import partition


def panel():
    d = {}
    for site in ("Yale", "Vienna"):
        d[site + "_lograte"] = np.arange(32, dtype=float)
        d[site + "_centered"] = np.arange(32, dtype=float) - 15
        d[site + "_reads"] = np.repeat([100.0, 200.0], 16)
        d[site + "_uncertainty_log_kdeg"] = np.arange(32) / 100
        d[site + "_replicates"] = np.ones(32)
    return pd.DataFrame(d, index=[f"g{i}" for i in range(32)])


def test_conditional_permutation_preserves_depth_and_joint_rate_identity():
    source = panel()
    exposed = partition(source, "shuffle_1")
    np.testing.assert_array_equal(exposed.Yale_reads, source.Yale_reads)
    for _, rows in source.groupby("Yale_reads"):
        np.testing.assert_array_equal(
            np.sort(exposed.loc[rows.index, "Yale_lograte"]), sorted(rows.Yale_lograte)
        )
    np.testing.assert_array_equal(exposed.Yale_lograte, exposed.Vienna_lograte)
    assert not np.array_equal(exposed.Yale_lograte, source.Yale_lograte)


def test_ablation_keeps_observed_coverage_and_leaves_missing_source_unobserved():
    source = panel()
    source.loc["g7", source.columns.str.startswith("Vienna_")] = np.nan
    limited = partition(source, "coverage")
    assert limited.loc["g7", "Yale_centered"] == 0 and np.isnan(
        limited.loc["g7", "Vienna_centered"]
    )
    assert limited.Yale_reads.nunique() == 1


def test_held_targets_are_structurally_missing_and_genes_never_cross_the_split():
    from repeat_rna_rate_identity import enrollment

    src = {}
    for key, genes in (("train", ["g1", "g1"]), ("query", ["g2", "g2"])):
        src[key + "_counts"] = np.ones((2, 8))
        src[key + "_sites"] = np.array(["Utrecht", "Boston"])
        src[key + "_genes"] = np.array(genes)
    src["train_y"] = np.array([0.5, 0.4])
    src["query_y"] = np.array([0.99, 0.99])
    combined, receiving = enrollment(src)
    np.testing.assert_array_equal(receiving, [False, False, True, True])
    assert np.isnan(combined["train_y"][receiving]).all()
    src["query_genes"][0] = "g1"
    import pytest

    with pytest.raises(ValueError, match="overlap"):
        enrollment(src)
