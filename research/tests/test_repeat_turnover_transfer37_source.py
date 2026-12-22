import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_transfer37_source import physical_fractions, retained


def test_unpermitted_genes_never_reach_numeric_conversion():
    stream = io.StringIO("Genes\tvalue\tother\nTRAIN\t3\tpoison\nHELD\tbad\tpoison\n")
    keep = retained(stream, "Genes", ["Genes", "value"], {"TRAIN"})
    assert keep.columns.tolist() == ["Genes", "value"] and keep.value.astype(
        float
    ).tolist() == [3.0]
    with pytest.raises(ValueError):
        retained(
            io.StringIO("Genes\tvalue\nX\t0\n"), "Genes", ["Genes", "wrong"], {"TRAIN"}
        )


def test_two_distinct_backbones_required_in_one_culture():
    import pandas as pd

    rows = pd.DataFrame(
        {
            "gene": ["G", "G", "G", "H", "H"],
            "sequence": ["AAA", "AAA", "BBB", "AAA", "CCC"],
            "rep": [1, 1, 1, 1, 2],
            "old": [0.8, 0.4, 0.1, 0.7, 0.6],
        }
    )
    found = physical_fractions(rows, ["G", "H"])
    assert (
        np.isclose(found[0, 0], 0.35)
        and np.isnan(found[0, 1:]).all()
        and np.isnan(found[1]).all()
    )
