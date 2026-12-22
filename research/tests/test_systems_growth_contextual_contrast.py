import numpy as np
from scripts import systems_growth_contextual_contrast as c


def test_controls_and_selected_leaders():
    labels = ['visible933','hidden933','pool933','dense933','old','new']
    groups = labels[:-2]+['previous_winner','expanded_winner']
    draws = np.array([[3.,5.,4.,5.,6.,4.],[2.,4.,3.,5.,5.,6.],[1.,2.,3.,7.,6.,5.]])
    z = dict(names=np.array(labels),groups=np.array(groups),winners=np.empty((1,0)),
             mae=10+draws[0],gains=draws,fixed_draws=draws,omissions=['all','one'])
    record = c.paired(z,dict(previous_winner=dict(winner='old'),expanded_winner=dict(winner='new')))
    assert record['expose']['gain']==2 and record['attention']['gain']==1
    assert record['thinning']['positive_omissions']==1 and record['selected']['positive_omissions']==0
    assert record['selected']['gain']==2 and record['selected']['expanded']=='new'
