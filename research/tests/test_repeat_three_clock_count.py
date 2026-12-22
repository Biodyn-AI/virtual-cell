import numpy as np
from repeat_three_clock_count import detect, grid


def test_predeclared_counters_recover_separated_nuclei_and_reject_one_pixel_speckles():
    y, x = np.mgrid[:80, :80]
    raw = np.full((80, 80), 7.0)
    for cy, cx in [(17, 12), (45, 60), (65, 25)]:
        raw += 50 * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 14)
    raw[12, 72] = 65
    for setting in grid():
        assert len(detect(raw, setting)) == 3
    assert len(detect(np.zeros_like(raw), grid()[0])) == 0
