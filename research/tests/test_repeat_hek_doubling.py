import numpy as np
import pytest

from repeat_hek_doubling import assay_snapshot, doubling_features, excluded_context


def test_snapshot_recovers_pooled_fraction_and_accounts_for_culture_disagreement():
    observations = np.array([[[1000, 100]] * 3, [[1000, 10], [1000, 90], [1000, 200]],
                             [[0, 0]] * 3])
    snapshot = assay_snapshot(observations)
    np.testing.assert_allclose(snapshot["fraction"][:2], 0.1)
    assert snapshot["fraction"][2] == pytest.approx(0.1)
    assert snapshot["variance"][1] > snapshot["variance"][0]
    with pytest.raises(ValueError):
        assay_snapshot(np.array([[[10, 11]] * 3]))


def test_exact_doubling_and_physical_ablation():
    initial = np.array([[[100000, k]] * 3 for k in (40000, 20000, 10000)])
    recent = initial.copy()
    recent[:, :, 1] //= 2
    fields, centers = doubling_features(initial, recent, np.full(3, np.log(2) / 2), 2)
    expected = recent[:, 0, 1] / recent[:, 0, 0] / 2
    for key in ("common_rate", "raw_exponential", "external_rate", "variance_shrinkage"):
        np.testing.assert_allclose(centers[key], expected, atol=1e-5)
    assert len(fields) >= 10 and all(np.isfinite(v).all() for v in fields.values())


def test_training_respects_chromosomes_and_budget_on_both_sites():
    genes = np.tile(["A", "B", "C", "D"], 2)
    sites = np.repeat(["Munich", "SanDiego"], 4)
    folds = np.tile([0, 0, 1, 2], 2)
    valid = np.array([True, True, False, True, True, True, True, True])
    pooled = excluded_context(genes, sites, folds, valid, 0, "pooled", budget=2)
    local = excluded_context(genes, sites, folds, valid, 0, "Munich", budget=2)
    assert len(set(pooled)) == 2 and valid[pooled].all() and (folds[pooled] != 0).all()
    np.testing.assert_array_equal(local, [3])


def test_withheld_chromosome_labels_cannot_change_its_forecast(monkeypatch):
    import repeat_hek_doubling_issue as issue
    cheap = lambda x, y, q: {"ridge": np.full(len(q), np.mean(y))}
    monkeypatch.setattr(issue, "train_models", cheap)
    genes = np.tile(["A", "B", "C", "D"], 2)
    folds = np.tile([0, 0, 1, 1], 2)
    observations = np.array([[[1000, 25 + i]] * 3 for i in range(len(genes))])
    fields, centers = doubling_features(observations, observations, np.full(len(genes), 0.1), 2)
    packet = dict(genes=genes, site=np.repeat(["Munich", "SanDiego"], 4), fold=folds,
                  chrom=folds, minimum=np.full(len(genes), 100), physical_names=np.array(list(centers)),
                  four_x=np.column_stack(list(fields.values())), four_center=np.column_stack(list(centers.values())),
                  four_y=np.arange(1, len(genes)+1) / 100, four_scale=np.full(len(genes), 0.1))
    before = issue.fit_field(packet, "four")
    packet["four_y"][folds == 0] = 0.5
    after = issue.fit_field(packet, "four")
    np.testing.assert_array_equal(before["values"][folds == 0], after["values"][folds == 0])
    assert (before["values"][folds == 1] != after["values"][folds == 1]).any()
