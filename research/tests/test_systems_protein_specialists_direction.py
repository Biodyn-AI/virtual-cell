"""Recover vector differences from exact pairwise mean squared errors."""
from itertools import combinations
import numpy as np
import pytest
from scripts import systems_protein_specialists_direction as review


def test_reconstructed_steps_and_alternate_quarters():
    rng = np.random.default_rng(42)
    a,n,b,c = x = rng.normal(size=(4,9,47))
    candidates = [*x]+[p*u+(1-p)*v for p in (.5,.25,.75) for u,v in combinations(x,2)]
    loss = np.square(candidates).mean(2).T
    target = .25*b+.75*c
    d,h = n-a,target-a
    stats = review.measure(loss,list('anbc'),'a','n','25:b+c')
    assert stats['size']==pytest.approx(np.mean(d*d))
    assert stats['leader_size']==pytest.approx(np.mean(h*h))
    assert stats['linear']==pytest.approx(-2*np.mean(a*d))
    assert stats['alignment']==pytest.approx(np.sum(d*h)/(np.linalg.norm(d)*np.linalg.norm(h)))
    loss[0,10] += .02
    with pytest.raises(AssertionError):
        review.measure(loss,list('anbc'),'a','n','25:b+c')
