import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_matched_orders_use_finite_sample_ranks_and_keep_medians():
    from division_intervals_matched import orders

    np.testing.assert_allclose(orders(np.arange(1, 25)), [1.0, 12.5, 24.0])
    np.testing.assert_allclose(orders(np.arange(100)), [4.0, 49.5, 95.0])


def test_shifted_residuals_equal_matched_times_when_base_median_is_constant():
    from division_intervals_matched import adapted

    t = np.arange(1.0, 31.0)
    same = np.full(len(t), 4.0)
    a = adapted(t, {"m": same}, {"m": np.array([4.0, 4.0, 4.0])})
    np.testing.assert_allclose(a["m_residual"], a["matched_age"])
    b = adapted(t, {"m": same}, {"m": np.array([5.0, 4.0, 3.0])})
    np.testing.assert_allclose(b["m_residual"] - a["m_residual"], np.tile([1.0, 0.0, -1.0], (3, 1)).T)


def test_reference_budget_selects_same_ids_before_enforcing_landmark_risk():
    from division_intervals_predict import matched_histories

    tracks = {f"set/labels/0304.{i}.npy": np.zeros((2, 240 if i % 2 else 160)) for i in range(40)}
    tracks["set/labels/0305.1.npy"] = np.zeros((2, 300))
    early = matched_histories(tracks, "0304", 24, 8)
    late = matched_histories(tracks, "0304", 24, 16)
    assert len(early[0]) == 24
    assert set(late[0]) < set(early[0]) and all("0304" in name for name in early[0])
