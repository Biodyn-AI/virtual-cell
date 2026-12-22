from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_eu_replicates_score import library_counts


def test_conditional_replicate_draws_preserve_library_multiplicity():
    groups = np.array(["A", "A", "B", "B", "B"])
    chosen = np.array([[0, 2], [1, 1], [2, 0]])
    counts = library_counts(groups, ["A", "B"], chosen, np.random.default_rng(42))
    np.testing.assert_array_equal(counts[:, :2].sum(1), 2 * chosen[:, 0])
    np.testing.assert_array_equal(counts[:, 2:].sum(1), 3 * chosen[:, 1])
