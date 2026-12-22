import numpy as np

from repeat_erk_akt_original_45_score import summarize


def test_cells_fields_and_acquisitions_have_declared_weights():
    fields = np.array(["Bern/d1/w/1"]*3 + ["Bern/d1/w/2", "Bern/d2/w/1"])
    truth = np.zeros(5)
    forecast = np.array([[0, 1], [0, 1], [0, 1], [2, 0], [4, 1]])
    report = summarize(fields, truth, forecast, ["two_reporter_relaxation", "constant"],
                       np.ones(5, bool))
    site = report["Bern"]
    assert site["mae"]["two_reporter_relaxation"] == 2.5
    assert site["mae"]["constant"] == 0.75
    assert site["strongest_gain"] == -1.75
