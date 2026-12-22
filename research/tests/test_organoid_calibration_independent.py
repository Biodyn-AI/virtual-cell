import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_organoid_recipient_calibration import metrics, l1_weight


def test_tissue_centering_and_clipped_absolute_deviation():
    y = np.array([[0, 3], [2, 1], [6, 6]], dtype=float)
    p = y + np.array([[5, 1], [5, 1], [-7, -2]])
    m = metrics(y, p, np.array(["a", "a", "b"]))
    assert m["within_tissue"] == 1
    assert np.isclose(m["mae"], 3.5)
    assert metrics(y, np.zeros_like(y), np.array(["a", "a", "b"]))["specificity"] == 0
    assert np.isclose(
        l1_weight(np.array([[0.2, 0.3, 0.8]]), np.zeros((1, 3)), np.ones((1, 3))), 0.3
    )


def test_deleting_a_row_from_even_or_odd_gene_median_including_ties():
    from verify_organoid_recipient_calibration import medians_without_one

    y = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 5.0], [5.0, 8.0], [9.0, 8.0]])
    for n in (4, 5):
        expected = np.stack(
            [np.median(np.delete(y[:n], i, axis=0), axis=0) for i in range(n)]
        )
        np.testing.assert_array_equal(medians_without_one(y[:n]), expected)
