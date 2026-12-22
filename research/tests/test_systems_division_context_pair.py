import itertools
import numpy as np
from scripts import systems_division_context_pair as pair


def test_reselect_on_resamples_and_deletions():
    names = ['a','b','ctx_anchor',pair.PAIR]
    losses = np.array([[0.,2.,.7,.3],[1.,2.,.1,.6],[2.,1.,.2,.4]])
    values = pair.compare(losses,names,losses[:,:2],names[:2])
    for key,columns in [('earlier',[0,1]),('anchor',[2])]:
        item = values[key]
        direct = []
        for ix in itertools.product(range(3),repeat=3):
            point = losses[list(ix)].mean(0)
            direct.append(point[columns].min()-point[-1])
        np.testing.assert_allclose(item['absolute']['95'],np.quantile(direct,[.025,.975]))
        for j in range(3):
            point = np.delete(losses,j,0).mean(0)
            np.testing.assert_allclose(item['omit'][j],point[columns].min()-point[-1])
    assert values['earlier']['relative'] is None and values['earlier']['undefined']==1
    assert values['anchor']['relative'] is not None
