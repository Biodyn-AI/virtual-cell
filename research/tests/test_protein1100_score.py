import numpy as np
from scripts.protein1100_score import summarize, passes


def test_reselect_on_omissions_and_resamples():
    costs = np.array([[0.,2.],[1.,2.],[4.,1.]])
    draws = {3:np.eye(3,dtype=int)*3}
    means, winner, omit, boot = summarize(costs,['first','second'],draws)
    np.testing.assert_allclose(means,5/3)
    assert winner=='first'
    np.testing.assert_allclose(omit,[1.5,1.5,.5])
    np.testing.assert_allclose(boot[3],[0.,1.,1.])


def test_one_adverse_omission_prevents_win():
    row = dict(gain=1.,omissions=[.1,-.01],absolute={3:{'97.5':[.01,.5]}})
    assert not passes(row)
    row['omissions'][1]=.01
    assert passes(row)
