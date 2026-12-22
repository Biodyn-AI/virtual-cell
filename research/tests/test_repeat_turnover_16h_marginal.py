import numpy as np
import pytest
from repeat_turnover_16h_marginal import match_distribution


def test_match_uses_all_enrolled_rows_and_averages_target_order_statistics_for_ties():
    score=np.array([.5,.1,.7,.5]);reference=np.array([.93,.11,.44,.60]);ix=[2,0,3,1]
    actual=match_distribution(score,reference)
    np.testing.assert_allclose(actual,[.52,.11,.93,.52]);np.testing.assert_equal(match_distribution(score[ix],reference[ix]),actual[ix])
    assert np.isclose(actual.mean(),reference.mean())
    with pytest.raises(ValueError):match_distribution(score,np.array([1.,np.nan,.2,.3]))
