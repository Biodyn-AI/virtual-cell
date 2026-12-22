import numpy as np
import pytest
from repeat_label_free_count_author import seeded_target, selected_count


def test_original_selection_includes_all_ties_at_twentieth_and_discards_large_seeds():
    rows = [{"selected": True, "G3": 80, "n": 10}] * 19 + [
        {"selected": True, "G3": 81, "n": 30},
        {"selected": True, "G3": 79, "n": 40},
        {"selected": False, "G3": 80, "n": 500},
    ]
    assert selected_count(rows, 80) == pytest.approx(260 / 21)
    assert np.isnan(selected_count([], 80))
    assert seeded_target("B2") == 80 and seeded_target("G12") == 201
    assert seeded_target("A1") == 115
