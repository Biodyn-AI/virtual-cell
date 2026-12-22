from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_crossstudy_replicates_score import (
    physical_bootstrap,
    physical_reference,
)


def test_independent_laboratory_blocks_need_no_matching_library_identifiers():
    raw = np.array([[[0.0], [1.0], [2.0]], [[4.0], [5.0], [6.0]]])
    values = np.stack([raw.mean(0), raw.mean(0), raw.mean(0) + 7], axis=1)
    groups = physical_bootstrap(
        raw,
        values,
        raw,
        ["donor-a", "donor-b"],
        ["map-a", "map-b"],
        ["s", "s", "t"],
        50,
    )
    for bank in groups.values():
        np.testing.assert_array_equal(bank[:, 0], bank[:, 1])
        assert (bank[:, 2] > bank[:, 0]).all()


def test_reference_does_not_change_with_row_order_or_measured_magnitude():
    raw = np.array([[[1.0], [np.nan]], [[2.0], [5.0]], [[4.0], [np.nan]]])
    names = np.array(["p1", "p2", "p3"])
    included, y, rest = physical_reference(raw, names, "31")
    idx = [2, 0, 1]
    same, q, other = physical_reference(raw[idx] + 50, names[idx], "31")
    np.testing.assert_array_equal(included, [True, False])
    np.testing.assert_array_equal(same, included)
    np.testing.assert_array_equal(q, y + 50)
    np.testing.assert_allclose(np.nanmean(rest, 0) + 50, np.nanmean(other, 0))
