import numpy as np
import pytest

from scripts.repeat_rna_tabdpt_retention import predict, stable_ids


def test_context_uses_whole_panel_before_selection_and_chromosome_specific_priors(tmp_path):
    genes = np.array(["ENSG00000000001.9", "ENSG00000000002", "ENSG00000000003"])
    counts = np.array(
        [
            [[[12, 20], [12, 20]], [[16, 20], [16, 20]]],
            [[[4, 20], [4, 20]], [[12, 20], [12, 20]]],
            [[[17, 20], [17, 20]], [[6, 20], [6, 20]]],
        ]
    )
    chrom = np.array([1, 2, 1])
    model = {
        "folds": {
            str(k): {"exponent": 1.5, "training_sequence_median": 0.2 + k / 10} for k in (0, 1)
        }
    }
    for fold in (0, 1):
        np.savez(tmp_path / f"donors_{fold}.npz", x=np.full((2, 16), fold), residual=np.zeros(2))
    visits = []

    def native(train, residual, query, checkpoint, device):
        visits.append((train[0, 0], query.copy()))
        return {"mean": np.full(len(query), 0.3), "median": np.full(len(query), -0.2)}

    portable = predict(
        genes,
        chrom,
        counts,
        4.0,
        {"ENSG00000000002": 0.8},
        model,
        tmp_path,
        query_genes=["ENSG00000000002", "ENSG00000000001"],
        engine=native,
    )
    np.testing.assert_equal(portable["genes"], genes[:2])
    np.testing.assert_equal(portable["chromosome_fold"], [1, 0])
    np.testing.assert_equal(portable["sequence_available"], [False, True])
    np.testing.assert_allclose(
        portable["predicted_mean"], np.clip(portable["physical"] + 0.3, 0, 1)
    )
    np.testing.assert_allclose(
        portable["predicted_median"], np.clip(portable["physical"] - 0.2, 0, 1)
    )
    assert {fold for fold, query in visits} == {0, 1}
    for fold, query in visits:
        assert query.shape == (1, 16) and query[0, 12] == 4
        np.testing.assert_allclose(query[0, 10], (24 + 0.5) / (40 + 1))
        np.testing.assert_allclose(query[0, 13], 0.3 if fold else 0.8)
        np.testing.assert_allclose(query[0, 15], query[0, 1] * query[0, 13])


def test_depth_filter_and_ineligible_requests(tmp_path):
    model = {"folds": {str(k): {"exponent": 1.5, "training_sequence_median": 0.2} for k in (0, 1)}}
    counts = np.zeros((1, 2, 2, 2), dtype=int)
    args = (np.array(["ENSG00000000001"]), np.array([1]), counts, 3.0, {}, model, tmp_path)
    out = predict(*args)
    assert all(len(value) == 0 for value in out.values())
    with pytest.raises(ValueError, match="ineligible"):
        predict(*args, query_genes=["ENSG00000000001"])
    with pytest.raises(ValueError, match="positive"):
        predict(*args[:3], 0, *args[4:])


def test_version_suffixes_cannot_create_duplicate_gene_contexts():
    with pytest.raises(ValueError, match="unique"):
        stable_ids(["ENSG00000000001.1", "ENSG00000000001.2"])
