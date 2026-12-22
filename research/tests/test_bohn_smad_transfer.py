from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_contrast_removes_separate_basal_offsets_and_time_matched_drift():
    from forecast_bohn_smad_state import centered_excess

    treated = np.array([7., 8., 14., 11.])
    control = np.array([1., 2., 4., 5.])
    assert centered_excess(treated, control, 1) == pytest.approx([0., 4., 0.])


def test_peak_is_found_in_each_cell_before_summarizing():
    from forecast_bohn_smad_state import cell_peaks

    time = np.array([0., 6., 12., 18.])
    values = np.array([[100., 100.], [7., 2.], [1., 8.], [100., 100.]])
    assert cell_peaks(values, time, 6, 12)["median_peak_ratio"] == 7.5


def test_three_collection_contrasts_respect_block_and_missing_row():
    from review_tgfb_myc_signaling import paired_log2

    assert paired_log2([4., 6., 8.], [1., 5., 9.])["paired_log2"] == [3., 1., -1.]
    with pytest.raises(ValueError):
        paired_log2([4., np.nan, 8.], [1., 5., 9.])


def test_quiescent_rna_error_uses_paired_replicates_then_equal_gene_weight():
    from score_bohn_smad_state import panel_scores

    scores = panel_scores({"A":[1.,3.], "B":[-2.,0.]}, {"A":1.5, "B":0.}, ["A","B"])
    assert scores["mean_absolute_log2_error"] == .75
    assert scores["individual_repeat_mae"] == pytest.approx([1.25,.75])
