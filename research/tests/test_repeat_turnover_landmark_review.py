import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_landmark_review import align, review_arrays


def test_independent_reviewer_matches_by_gene_and_rejects_late_query_value():
    genes = np.array(["B", "C", "A"])
    np.testing.assert_array_equal(align(genes, np.array(["C", "A"])), [1, 2])
    with pytest.raises(ValueError, match="duplicate"):
        align(np.array(["B", "B"]), np.array(["B"]))
    with pytest.raises(ValueError, match="unavailable"):
        align(genes, np.array(["NOT_ASSAYED"]))
    early = {"ids": genes, "anchor": np.array([True, False, False])}
    local = {
        "ids": genes[::-1],
        "anchor": early["anchor"][::-1],
        "physical": np.ones((3, 2, 3)),
        "count": np.full((3, 2, 3), 2),
    }
    with pytest.raises(ValueError, match="held"):
        review_arrays(early, local, {})
