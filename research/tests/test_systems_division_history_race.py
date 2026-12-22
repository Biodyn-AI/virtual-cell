import itertools
import numpy as np
from scripts.systems_division_history_race import compare


def test_reselected_best_in_every_draw():
    bank = np.array([[0.,2.],[1.,2.],[2.,1.]])
    paired = np.array([.3,.6,.4])
    result = compare(bank,paired,['a','b'])
    assert result['winner']=='a' and result['undefined']==1 and result['relative'] is None
    direct = [bank[list(i)].mean(axis=0).min()-paired[list(i)].mean()
              for i in itertools.product(range(3),repeat=3)]
    np.testing.assert_allclose(result['absolute']['95'],np.quantile(direct,[.025,.975]))
    for j in range(3):
        keep = np.arange(3)!=j
        np.testing.assert_allclose(result['omit'][j],bank[keep].mean(0).min()-paired[keep].mean())
