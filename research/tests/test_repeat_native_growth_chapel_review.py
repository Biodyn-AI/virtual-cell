import numpy as np
from repeat_native_growth_chapel_review import compare


def test_single_acquisition_measurement_ranks_remain_descriptive_and_rounded_counts_preserved():
    names = ["kinetic", "simple", "duplicate"]
    counts = np.array([4.25, 5., 5.])
    change = np.log2((counts + 1) / 3)
    scores = compare(names, change, counts, 2, 5)
    assert scores["count"]["kinetic"] == {"absolute_error": 0.75, "rank": 3}
    assert scores["count"]["simple"] == {"absolute_error": 0., "rank": 1}
    assert scores["log2"]["duplicate"]["rank"] == 1
