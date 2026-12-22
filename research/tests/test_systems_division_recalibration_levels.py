import numpy as np
from scripts import systems_division_recalibration_levels as side
from scripts import systems_division_renewal_score as score


def test_new_pairs_and_held_control():
    rng = np.random.default_rng(38)
    p = rng.random((20,4))
    ours = rng.random(20)
    f = np.tile([11,13],10)
    y = rng.integers(0,2,20)>0
    units = np.unique(f)
    names = ['a','b','c',side.LEVELS]
    base = score.losses(f,f,y,p,[ours])
    labels,loss,extra = side.replace(f,y,p,ours,names,units,base[0],base[1])
    assert len(labels)==10 and side.LEVELS not in str(labels)
    forecasts = dict(zip(names[:-1]+[side.NOMINEE],[*p[:,:-1].T,ours]))
    assert set(extra)=={side.NOMINEE}|{s+'+'+side.NOMINEE for s in names[:-1]}
    for j,key in enumerate(labels):
        est = np.mean([forecasts[x] for x in key.split('+')],axis=0)
        expected = [np.mean((est[f==g]-y[f==g])**2) for g in units]
        np.testing.assert_allclose(loss[:,j],expected,atol=1.e-14)
