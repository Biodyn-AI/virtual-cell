"""Recompute all pair weights after a plate, drug-pair, line or date omission."""
import numpy as np
import pytest

from scripts import repeat_nci_surface_leave as leave


def test_reweighting_including_lost_and_repeated_pairs():
    rng = np.random.default_rng(42)
    pairs = np.array(list('aaabbcddddf'))
    groups = np.array(list('xxyxxzzzyyz'))
    values = rng.uniform(size=(len(pairs),6))
    for grouping in (pairs,groups,np.arange(len(pairs)).astype(str)):
        check = leave.omissions(values,pairs,grouping)
        for group in np.unique(grouping):
            keep = grouping != group
            score = np.mean([values[keep & (pairs==k)].mean(0) for k in set(pairs[keep])],axis=0)
            assert check[group] == pytest.approx(score[:-1].min()-score[-1],abs=1.e-13)


def test_missing_or_uninformative_design():
    x = np.arange(6.).reshape(3,2)
    with pytest.raises(ValueError):
        leave.omissions(x,['1','2','3'],['a']*3)
    x[0,0] = np.nan
    with pytest.raises(ValueError):
        leave.omissions(x,['1','2','3'],['a','b','b'])
