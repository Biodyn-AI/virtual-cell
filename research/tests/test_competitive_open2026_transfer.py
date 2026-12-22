import sys
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import competitive_open2026_transfer as transfer


def test_cached_row_reader_matches_noncontiguous_csr():
    x = sparse.csr_matrix([[1, 0, 4], [0, 0, 0], [0, 8, 0], [5, 3, 2]])
    section = {"indptr": x.indptr, "data": x.data, "indices": x.indices}
    actual = transfer.CachedRows(section, 3)[np.array([0, 2, 3])]
    np.testing.assert_array_equal(actual.toarray(), x[[0, 2, 3]].toarray())


def test_log_effect_direct_and_flat_are_compositional():
    ctrl = np.array([.3, .7])
    np.testing.assert_array_equal(transfer.log_effect(ctrl, ctrl), [0, 0])
    anchored = transfer.transfer_composition(ctrl, np.array([[.01, .99]]), ctrl[None, :], 1.)
    np.testing.assert_allclose(anchored, [[.01, .99]])


def test_observed_effect_uses_target_depth_across_strata():
    import pandas as pd
    from competitive_open2026_score import matched_bulk

    cells = pd.DataFrame({"batch": [1, 1, 2, 2], "line": ["A"] * 4, "target": ["X", "CONTROL"] * 2})
    counts = np.array([[9, 0], [1, 9], [0, 1], [8, 2]])
    perturbation, matched, n = matched_bulk(cells, counts, ["X"])
    np.testing.assert_array_equal(n, [2])
    np.testing.assert_allclose(perturbation[0], [.9, .1])
    np.testing.assert_allclose(matched[0], [.17, .83])
