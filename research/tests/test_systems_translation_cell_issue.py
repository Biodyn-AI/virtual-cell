"""Numeric controls and counting conventions on a small network."""
import numpy as np
import pytest
from test_systems_translation_cell import fixture,DRIVE,MINUTES
from scripts import systems_translation_cell_issue as issue


def test_lengths_and_clocks():
    known = np.array([True,False,True])
    lengths = np.array([1.,2.,3.])
    ref = dict(cds_nt=np.array([45.,np.nan,360.]),valid=known)
    clocks = dict(original=np.array([320.,240.,600.]),location=np.array([9.,10.,11.]),
                  order=np.array([2,1,0]))
    def select(label):
        return issue.parameters(ref,lengths,clocks,label)
    length,half = select('coupled')
    np.testing.assert_equal(length,[15.,2.,120.])
    np.testing.assert_equal(half,[512.,1024.,2048.])
    np.testing.assert_equal(select('equal_length')[0],15.)
    np.testing.assert_equal(select('uncalibrated')[1],clocks['original'])
    np.testing.assert_equal(select('shuffle')[1],half[::-1])
    np.testing.assert_equal(select('constant')[1],1440.)
    ref['cds_nt'][0] = 4.
    with pytest.raises(ValueError):
        select('coupled')


def test_count_reconciliation_and_threshold():
    cell = fixture()
    base,bounds = issue.integrate(*cell,DRIVE,MINUTES)
    nominal = issue.degrees(*cell)
    report = issue.validate(base,bounds,base,nominal,cell[2].forced,'coupled')
    assert report['small']['coordinates']==nominal
    assert report['large']['coordinates']==nominal
    assert report['small']['changed']>=report['large']['changed']>0
    with pytest.raises(ArithmeticError):
        issue.validate(base,bounds,base,nominal,cell[2].forced,'zero')
    with pytest.raises(ArithmeticError):
        issue.validate(base,bounds,base,nominal+1,cell[2].forced,'coupled')
    with pytest.raises(ArithmeticError):
        issue.validate(dict(base,protein=base['protein']+.002),bounds,base,nominal,cell[2].forced,'half_step')
    with pytest.raises(ArithmeticError):
        issue.validate(base,dict(bounds,mass=.001),base,nominal,cell[2].forced,'coupled')
