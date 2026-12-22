import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_organoid_rna_identity import compare_profiles


def test_closest_means_lowest_distance_in_both_directions():
    a = np.array([[0, 2, 1], [2, 1, 0], [1, 0, 2]], dtype=float)
    scores = compare_profiles(a, a[[2, 0, 1]])
    assert scores["rmse"].argmin(1).tolist() == [1, 2, 0]
    assert scores["pearson"].argmax(0).tolist() == [2, 0, 1]
