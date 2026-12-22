import numpy as np
from repeat_label_free_count_models import bank, group_folds


def test_training_groups_stay_whole_when_possible():
    groups = np.repeat(["A", "B", "C", "D"], 3)
    for train, test in group_folds(groups):
        assert set(groups[train]).isdisjoint(groups[test])
    assert sum(len(te) for _, te in group_folds(groups)) == len(groups)


def test_coupled_count_moves_with_unseen_density_and_all_methods_share_rows():
    v = np.linspace(0.05, 0.70, 36)
    y = 100 * (-np.log1p(-v)) + 2
    rows = [
        {
            "source_width": 300,
            "source_height": 300,
            "peak_bright_r8_t2": 42 * x,
            "area_r8_t2": x * 90000 / (np.pi * 64),
            "texture_r8": x,
        }
        for x in v
    ]
    out = bank(rows[:24], y[:24], rows[24:], np.repeat(["A", "B", "C", "D"], 6))
    assert "coupled/overlap_pool50" in out
    assert out["coupled/overlap_pool50"][-1] > out["coupled/overlap_pool50"][0]
    assert all(
        x.shape == (12,) and np.all(np.isfinite(x)) and np.all(x >= 0)
        for x in out.values()
    )
    assert out["median"][0] == np.median(y[:24])


def test_residual_correction_and_exact_ablations_are_present():
    n = 48
    v = np.linspace(0.03, 0.65, n)
    y = 15 + np.where(v > 0.27, 110, 15) * v
    rows = [
        {
            "source_width": 300,
            "source_height": 300,
            "peak_bright_r8_t2": 12 * z,
            "area_r8_t2": z * 90000 / (np.pi * 64),
            "texture_r8": 1.0 * (z > 0.27),
        }
        for z in v
    ]
    out = bank(rows[:32], y[:32], rows[32:], np.repeat(list("abcdefgh"), 4))
    for key in (
        "coupled/overlap_residual_extra",
        "coupled/overlap_residual_ridge",
        "ablation/no_object_residual_extra",
        "ablation/no_area_residual_extra",
        "extra_trees/1",
        "ridge/10",
    ):
        assert key in out
    assert not np.array_equal(
        out["coupled/overlap_residual_extra"], out["extra_trees/1"]
    )


def test_calibration_gate_reacts_to_held_reference_errors():
    from repeat_label_free_count_models import preference

    assert preference([0, 0, 0], [1, 1, 1]) == 0.95
    assert preference([1, 1, 1], [0, 0, 0]) == 0.05
    assert preference([1, 2], [1, 2]) == 0.5


def test_instance_mass_and_missed_counts_use_same_local_supervision_and_zero_fallback():
    from repeat_label_free_count_models import native_mass_models

    def features(n, a, direction):
        return {
            "native_count_net_d30": n,
            "native_area_net_d30": a,
            "source_height": 100,
            "source_width": 100,
            "style_net_0": direction,
            "style_net_1": 1.2,
        }

    training = [features(i, i / 100, 1 + i / 100) for i in [3, 5, 8, 9, 12, 16, 19, 21]]
    target = [2 * i for i in [3, 5, 8, 9, 12, 16, 19, 21]]
    queries = [features(10, 0.10, 1.1), features(0, 0, 1.0)]
    out = native_mass_models(
        training, target, queries, ["a", "b", "c", "d"] * 2, np.log2([21, 8])
    )
    assert all(np.isfinite(v).all() for v in out.values())
    assert abs(out["coupled/instance_mass"][0] - np.log2(21)) < 0.20
    assert np.isclose(out["coupled/instance_mass"][1], 3.0)
    assert "native_mass/direct_style" in out and "native_mass/no_occupancy" in out
