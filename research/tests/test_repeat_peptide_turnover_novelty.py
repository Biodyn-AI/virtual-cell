import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_peptide_turnover_novelty import novel_rows


def test_a_gene_in_either_historical_source_is_exposed():
    ids = np.array(["A", "B", "C", "D"])
    local = {
        "ids": ids,
        "anchor": np.array([False, False, False, True]),
        "novel_to_prior_assays": np.array([True, True, False, True]),
    }
    panel = {
        "ids": ids,
        "measures": np.array(["gene_observed"]),
        "measured": np.array([[0.0], [1.0], [0.0], [0.0]]),
    }
    assert ids[novel_rows(local, panel)].tolist() == ["A"]
    with pytest.raises(ValueError):
        novel_rows(local, panel | {"ids": ids[::-1]})
