import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_rna_source import donor_contrast, transcript_effect


def test_gene_expression_uses_measured_transcript_support_not_effect_magnitude():
    z = pd.DataFrame(
        {
            "gene_name": ["A", "A", "B"],
            "geneIDs": ["ENST2", "ENST1", "ENST3"],
            "baseMean": [4, 12, 30],
            "log2FoldChange": [8.0, -0.2, 0.7],
        }
    )
    y = transcript_effect(z, {"A": "A", "B": "B"})
    assert y.loc["A", "logfc"] == -0.2 and y.loc["A", "support"] == 2


def test_unequal_technical_repeats_retain_equal_donor_weight():
    counts = pd.DataFrame(
        {
            "A0a": [100, 100],
            "A0b": [100, 100],
            "A4": [100, 100],
            "B0": [75, 225],
            "B4": [225, 75],
        },
        index=["G1", "G2"],
    )
    meta = pd.DataFrame(
        {
            "sample": counts.columns,
            "donor": ["a", "a", "a", "b", "b"],
            "hour": [0, 0, 4, 0, 4],
        }
    )
    z = donor_contrast(counts, meta)
    expected = np.log2((750000.5) / (250000.5)) / 2
    np.testing.assert_allclose(z.loc["G1", "logfc"], expected)
    assert z.loc["G1", "support"] == 2
