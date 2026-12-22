import numpy as np
from repeat_label_free_count_features import measure, select_history


def test_peaks_follow_object_number_and_ignore_intensity_offset():
    yy, xx = np.mgrid[:256, :256]
    img = np.zeros_like(xx, dtype=float)
    for cy, cx in [(60, 60), (60, 170), (170, 60), (170, 170)]:
        img += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 75)
    a = measure(img)
    b = measure(img + 100)
    assert a["peak_bright_r8_t2"] == 4
    assert a["peak_bright_r8_t2"] == b["peak_bright_r8_t2"]
    assert all(np.isfinite(v) for v in a.values())
    assert measure(np.zeros((400, 512)))["area_r4_t4"] == 0


def test_balanced_historical_coverage_is_deterministic():
    rows = [
        {"field": f"{d}_{i}", "group": d, "site": "Munich", "role": "historical"}
        for d in ["a", "b"]
        for i in range(13)
    ]
    got = select_history(rows, nper=7)
    assert len(got) == 14 and select_history(rows[::-1], nper=7) == got


def test_history_plane_cache_recovers_interrupted_write(tmp_path):
    from repeat_label_free_count_features import save_plane

    p = tmp_path / "history.npz"
    p.write_bytes(b"broken")
    a = np.arange(1024, dtype=np.uint8).reshape(32, 32)
    save_plane(p, a)
    with np.load(p) as saved:
        assert np.array_equal(saved["brightfield"], a)
