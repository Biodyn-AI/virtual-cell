import numpy as np
from repeat_erk_poststim_historical_score import summarize


def test_reselects_the_strongest_rival_on_resampled_groups():
    names = ["nominee", "constant", "linear"]
    losses = np.array([[1, 0, 3], [1, 3, 0.]])
    report = summarize(losses, names, 0)
    assert report["rank"] == 1
    assert report["gain"] == .5
    assert report["group_paired_gain_95"] == [-1., .5]
    assert report["strongest"] == ["constant", "linear"]
