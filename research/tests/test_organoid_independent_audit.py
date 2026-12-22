import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_organoid_genome_by_patient import paired_metrics


def test_removing_each_tissue_gene_mean_recovers_reversed_within_tissue_responses():
    true = pd.DataFrame(
        [[2.0, 12.0], [4.0, 14.0], [100.0, -100.0], [102.0, -98.0]],
        index=["a", "b", "c", "d"],
        columns=["gene1", "gene2"],
    )
    labels = pd.Series(["x", "x", "y", "y"], index=true.index)
    predicted = true.groupby(labels).transform("mean") * 2 - true
    metrics = paired_metrics(true, predicted, labels)
    assert metrics["tissue_centered_paired_correlation"] == pytest.approx(-1)
    assert metrics["mae_observation_weighted"] == 2
    true.loc["b", "gene2"] = np.nan
    assert paired_metrics(true, predicted, labels)["n"] == 7
