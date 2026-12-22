"""946. Distinguish a changed input curve and changed transferred values."""
import numpy as np
from scripts import systems_growth_interactions_contrast as supplement


def test_exchange_summary():
    additions = np.zeros((5,4,11))
    additions[-1,:,2] = [2,0,4,0]
    additions[-1,:,6] = [0,5,8,0]
    decisions = np.array([3.,1.,-5.,7.])
    report = supplement.exchange(additions,decisions)
    assert report['wells']==4 and report['same_curve']==2 and report['same_median']==2
    assert report['same_block']==1 and report['same_block_final']==7.
    assert report['median_exchange']==1. and report['median_final']==4.
    additions[-1,:,4] += 1.
    assert supplement.exchange(additions,decisions)['same_block_final'] is None
