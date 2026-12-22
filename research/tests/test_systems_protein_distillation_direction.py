"""A post hoc comparison of corrections toward or away from the observations."""
from itertools import combinations
import numpy as np
import pytest
from scripts.systems_protein_distillation_direction import components


def test_direction_cost_and_alignment():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(5,12,24))
    a,b,c,d,e = x
    values = [*x]+[u*p+v*(1-p) for p in (.5,.25,.75) for u,v in combinations(x,2)]
    loss = np.square(values).mean(2).T
    stats = components(loss,list('abcde'),'a','b','c','d','75:b+e')
    step = b-a
    assert stats['linear']==pytest.approx(-2*np.mean(a*step))
    assert stats['size']==pytest.approx(np.mean(step**2))
    assert stats['gain']==pytest.approx(np.mean(a**2-b**2))
    for control,key in ((c,'cycle'),(d,'no_offset')):
        delta = control-a
        cosine = np.sum(step*delta)/(np.linalg.norm(step)*np.linalg.norm(delta))
        assert stats[key]==pytest.approx(cosine)
