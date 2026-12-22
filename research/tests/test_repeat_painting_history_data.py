import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_history_data import balanced_plates, projected_fields


def test_plate_sampling_balances_batches_and_is_input_order_invariant():
    p = pd.DataFrame(
        {
            "Metadata_Plate": list("abcdefgh"),
            "Metadata_Batch": ["x"] * 2 + ["y"] * 3 + ["z"] * 3,
        }
    )
    picked = balanced_plates(p, 6)
    assert set(picked) == set(balanced_plates(p.iloc[::-1], 6))
    assert p[p.Metadata_Plate.isin(picked)].groupby(
        "Metadata_Batch"
    ).size().tolist() == [2, 2, 2]


def test_received_body_query_rows_are_excluded_both_at_source_and_output():
    wells = np.array(["A01", "A02", "B01", "B02"])
    assignments = pd.Series(["DMSO", "calibrator", "protected", "unused"], index=wells)
    calls = []

    def select(names, features):
        calls.append((set(names), tuple(features)))
        return pd.DataFrame(1.0, index=names, columns=features)

    _, _, body, nuc = projected_fields(
        wells, assignments, {"calibrator"}, {"protected"}, "inputs", select
    )
    assert calls[0][0] == {"A01", "A02"}
    assert calls[1][0] == {"A01", "A02", "B01"}
    assert "B01" not in body.index and "B01" in nuc.index
