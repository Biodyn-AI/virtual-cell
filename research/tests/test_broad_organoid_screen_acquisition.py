import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from acquire_broad_organoid_screens import align_chunk


def test_gene_and_screen_order_are_explicit_and_null_is_preserved():
    body = {"10": {"SC-3": 3.0, "SC-1": None}, "1": {"SC-1": 1.0, "SC-3": 2.0}}
    out = align_chunk(body, ["SC-1", "SC-3"], ["1", "10"])
    np.testing.assert_allclose(out, [[1.0, np.nan], [2.0, 3.0]], equal_nan=True)
    with pytest.raises(ValueError):
        align_chunk(body, ["SC-1", "SC-3"], ["1", "2"])
    with pytest.raises(ValueError):
        align_chunk(body, ["SC-1", "SC-4"], ["1", "10"])


def test_aggregated_control_columns_are_aligned_to_genes_and_count_is_checked():
    from acquire_broad_organoid_screens import align_control

    summary = {"mean": {"10": 0.8, "1": None}, "count": {"10": 3, "1": 0}}
    np.testing.assert_allclose(
        align_control(summary, ["1", "10"], 3), [[np.nan, 0.8], [0, 3]], equal_nan=True
    )
    with pytest.raises(ValueError):
        align_control(summary, ["1", "10"], 2)
