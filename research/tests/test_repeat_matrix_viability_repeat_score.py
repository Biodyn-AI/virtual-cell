import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_viability_repeat_score import experiment, verify_release


def test_single_repeat_is_preselected_and_does_not_skip_missing_measurements():
    rows = pd.DataFrame(
        {
            "id": ["case1", "case1", "case1", "case2", "case3"],
            "same_project": [True, True, False, True, True],
            "priority": ["b", "a", "0", "b", "a"],
            "repeat_plate": ["B", "A", "X", "C", "D"],
            "viability": [10.0, np.nan, 99.0, 40.0, 20.0],
        }
    )
    single = experiment(rows, same_project=True).set_index("id")
    assert single.loc["case1", "repeat_plate"] == "A"
    assert np.isnan(single.loc["case1", "viability"])
    assert single.loc["case1", "median_all"] == 10.0
    assert single.loc["case2", "viability"] == 40.0


def test_absent_release_is_rejected_before_source_reads(tmp_path):
    with pytest.raises(ValueError, match="release"):
        verify_release(tmp_path)


def test_rescued_fit_uses_all_matched_rows_where_initial_fit_failed():
    from repeat_matrix_viability import NOMINEE
    from repeat_matrix_viability_repeat_score import compare

    ids = np.array(["first", "second", "third"])
    cases = pd.DataFrame(
        {
            "id": ids,
            "viability": [3.0, 4.0, 5.0],
            "median_all": [3.0, 4.0, 5.0],
            "pair": ["a", "a", "a"],
            "line": ["x", "x", "x"],
            "plate": ["p", "p", "p"],
            "repeat_plate": ["q", "q", "q"],
        }
    )
    bank = {
        NOMINEE: np.array([3.0, 3.0, 5.0]),
        "published_surface/braid": np.array([3.0, np.nan, 5.0]),
        "published_rescue/braid": np.array([3.0, 4.0, 5.0]),
    }
    report = compare(cases, bank, ids, np.arange(3.0, 6.0), 80)
    assert report["expanded_field_before_rescue"]["scored"] == 2
    assert report["expanded_field_with_rescued_surfaces"]["scored"] == 3


def test_plate_components_link_a_barcode_on_opposite_sides_and_reused_repeats():
    from repeat_matrix_viability_repeat_score import acquisition_components

    labels = acquisition_components(
        ["project/1", "project/2", "project/4", "other/1"],
        ["project/2", "project/3", "project/3", "other/2"],
    )
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] != labels[0]
