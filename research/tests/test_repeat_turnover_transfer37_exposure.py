import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_separate_same_gene_historical_training_from_observed_early_only_gene():
    from repeat_turnover_transfer37_exposure import classify

    early = {
        "ids": np.array(["A", "B", "C", "D", "E"]),
        "novel_to_prior_assays": np.array([0, 1, 1, 1, 1], bool),
        "anchor": np.array([0, 0, 0, 0, 1], bool),
    }
    scopes = classify(early, {"B"}, {"C"})
    assert scopes["historically_unseen"] == ["C", "D"]
    assert scopes["also_unseen_in_babraham_early"] == ["D"]
