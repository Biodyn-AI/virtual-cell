import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from organoid_external_combination import forecasts


def test_source_null_recovers_matched_bliss_and_hsa():
    solo = np.array([[0.2, 0.9], [0.7, 0.3]])
    predictions = forecasts(solo, 0.0)
    np.testing.assert_allclose(predictions["partial_source"], [0.18, 0.21])
    np.testing.assert_allclose(predictions["hsa"], [0.2, 0.3])


def test_bar_interior_excludes_narrow_error_bar():
    from digitize_organoid_combination import bar_top

    canvas = np.full((30, 30, 3), 255, dtype=np.uint8)
    canvas[11:25, 2:28] = [200, 30, 40]
    canvas[4:11, 13:15] = [10, 10, 10]
    assert 10 <= bar_top(canvas, 14, 0, 25) <= 11


def test_error_interval_allows_both_endpoints_inside_the_digitization_range():
    from organoid_external_combination import error_interval

    np.testing.assert_allclose(error_interval(0.5, 0.4, 0.6, 0.01), [0, 0.11])
    np.testing.assert_allclose(error_interval(0.8, 0.3, 0.4, 0.01), [0.39, 0.51])
