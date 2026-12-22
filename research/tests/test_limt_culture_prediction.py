from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_limt_culture_prediction import disjoint_pairs


def test_all_ordered_predictions_use_distinct_treated_and_basal_cultures():
    comparisons = disjoint_pairs(["a","b","c"],["x","y"])
    assert len(set(comparisons)) == 12
    assert all(len({a,b,c,d}) == 4 for (a,b),(c,d) in comparisons)
    assert len({target for _,target in comparisons}) == 6
