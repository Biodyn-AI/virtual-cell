import numpy as np
from scripts.systems_growth_consensus_winners import against


def test_reselected_reference_uses_each_omission():
    z = dict(groups=np.array(['previous','previous_winner','expanded_winner']),
             winners=np.zeros((6,1)),omissions=np.arange(3),
             gains=np.array([[4,4,2],[1,2,2],[3,4,2],[1,2,2],[3,4,2],[5,6,2.]]),
             fixed_draws=np.array([[2,2],[4,2],[6,2]]))
    d = against(z,'previous','previous_winner')
    assert d['gain']==2.
    assert d['fixed']['positive']==1 and d['fixed']['worst']==0.
    assert d['reselected']['positive']==1 and d['reselected']['worst']==-1.
    np.testing.assert_allclose(d['reselected']['interval97_5'],[-.95,2.95])
