import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_paired_training_keeps_measured_early_and_disjoint_late_rows():
    from repeat_turnover_local_peptide_source import make_matrix

    ids = np.array(["A", "B"])
    specification = {
        "ids": ids,
        "anchor": np.array([True, False]),
        "early": np.array([[0.5], [0.6]]),
        "late_cal": np.array([[0.25], [np.nan]]),
        "physical": np.array(["1"]),
        "condition": np.array(["WT"]),
    }
    early = pd.DataFrame(
        {
            "gene": ["A", "A", "B", "B"],
            "sequence": ["AAK", "ABK", "BAK", "BBK"],
            "rep": [1] * 4,
            "old": [0.4, 0.6, 0.4, 0.8],
            "timed_intensity": [8.0, 9.0, 2.0, 3.0],
        }
    )
    later = pd.DataFrame(
        {
            "gene": ["A", "A"],
            "sequence": ["AAK", "ACK"],
            "rep": [1, 1],
            "old": [0.2, 0.3],
        }
    )
    built = make_matrix(specification, early, later)
    assert np.isfinite(built["matched_late"]).sum() == 1
    assert np.all(np.isnan(built["matched_late"][built["parent"] == 1]))
    assert built["has_assay"].tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="outside"):
        make_matrix(specification, early, pd.concat([later, later.assign(gene="B")]))
