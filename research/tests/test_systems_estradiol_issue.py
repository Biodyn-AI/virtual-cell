import numpy as np
from pathlib import Path
import pytest

from scripts.systems_estradiol_issue import checked, physiology, conservation


def test_physiology_provenance():
    span,half,measured=physiology(np.array([1.,0.,0.,0.]),np.array([2.,2.,0.,0.]),
        np.array([3.,3.,3.,np.nan]),np.array([15.,1440.,14.9,1441.]))
    np.testing.assert_array_equal(span,[1.,2.,3.,16000.])
    np.testing.assert_array_equal(half,[15.,1440.,240.,240.])
    np.testing.assert_array_equal(measured,[True,True,False,False])


def test_fail_closed_on_digest(tmp_path:Path):
    p=tmp_path/'x'
    p.write_text('a')
    with pytest.raises(ValueError):
        checked(p,'0'*64)


def test_balance_requires_free_ribosomes():
    population=np.array([1.,1.])
    state=dict(A=population,M=population,Y=.2*population,P=population,basal_young=.2*population,
               free=population,loading=population,probability=.2*population)
    assert conservation(state)['capacity']<1e-14
    with pytest.raises(ValueError):
        conservation(dict(state,free=.9*population))
