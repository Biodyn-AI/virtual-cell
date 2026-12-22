import numpy as np
import pytest

from scripts.repeat_surface_depth_scores import summarize
from scripts.repeat_surface_summary import lines, check_subset


def test_summary_matches_stored_winner_with_relative_margins_and_omissions():
    scores = np.array([[.4,.6,.3],[.5,.4,.32],[.4,.4,.31]])
    methods = ['a','b','candidate']
    stats = summarize(scores, methods, draws=40, detailed=True)
    row = lines('Oxford','candidate','full',stats)
    assert row['winner']=='a' and row['rank']==1 and row['independent_units']==3
    assert row['gain'] == pytest.approx((.4+.5+.4)/3-.31)
    assert row['gain_pct'] > 5 and row['passes_5pct_point']
    assert row['min_leave_one_gain']==min(stats['leave_one_gain'])
    assert row['lower_pct_97_5']==stats['percent_uncertainty']['interval97_5'][0]


def test_cross_field_error_checks_align_methods_and_donors():
    full = dict(methods=['a','b','c'], donors=['U','V'], scores=[[1,2,3],[2,3,4]])
    smaller = dict(methods=['c','a'], donors=['U','V'], scores=[[3,1],[4,2]])
    check_subset(smaller, full)
    with pytest.raises(AssertionError):
        check_subset({**smaller, 'donors':['V','U']}, full)
    with pytest.raises(AssertionError):
        check_subset({**smaller, 'scores':[[3,0],[4,2]]}, full)
