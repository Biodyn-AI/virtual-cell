"""Synthetic whole-chromosome RNA alignment and exclusion checks."""
import numpy as np
import pytest

from scripts import systems_egf_folds as f


def assays():
    return {
        'early':(np.array(['B','other','A']),np.array([10,20]),
                 np.array([[-.7,np.nan],[4.,5.],[0.,.9]])),
        'late':(np.array(['C','A']),np.array([20]),np.array([[.4],[-1.]]))
    }


def test_signed_exact_alignment():
    x = f.align(np.array(['A','B','C','b']),assays(),{'early':[10,20],'late':[20]})
    assert x.dtype==np.float64
    np.testing.assert_array_equal(x,[[0.,.9,-1.],[-.7,np.nan,np.nan],
                                     [np.nan,np.nan,.4],[np.nan,np.nan,np.nan]])


@pytest.mark.parametrize('bad',('coding','gene','time','duplicate','shape','missing','extra','infinite'))
def test_refuse_ambiguous_labels(bad):
    genes = np.array(['A','B','C'])
    series = assays()
    clocks = {'early':[10,20],'late':[20]}
    if bad=='coding':
        genes[2]='A'
    elif bad=='gene':
        series['early'][0][0]='A'
    elif bad=='time':
        series['early'][1][:]=[20,10]
    elif bad=='duplicate':
        series['early'][1][:]=[20,20]
        clocks['early']=[20,20]
    elif bad=='shape':
        series['early']=(*series['early'][:2],np.zeros((2,3)))
    elif bad=='missing':
        del series['late']
    elif bad=='extra':
        series['unknown']=series['late']
    else:
        series['late'][2][0,0]=np.inf
    with pytest.raises(ValueError):
        f.align(genes,series,clocks)


def test_every_held_entry_is_unavailable():
    chrom = np.array(['1','5','X','Y','MT','unplaced','2','22','3'])
    y = np.arange(len(chrom)*17,dtype=float).reshape(len(chrom),17)
    y[0,0]=np.nan
    y[-1]=np.nan
    groups,train = f.partition(chrom,y)
    np.testing.assert_array_equal(groups,[1,1,3,0,0,0,2,2,3])
    for k,bank in enumerate(train):
        held = groups==k
        assert np.isnan(bank[held]).all()
        np.testing.assert_array_equal(y[~held],bank[~held])
        changed=y.copy()
        changed[held]=-300.
        np.testing.assert_array_equal(bank,f.partition(chrom,changed)[1][k])
    np.testing.assert_array_equal(np.isfinite(train).sum(0),3*np.isfinite(y))


def test_wrong_roster_or_clock_width():
    for chrom,y in [(list('1234'),np.ones((4,16))),(list('1111'),np.ones((4,17))),
                    (list('1234'),np.ones((5,17))),(list('1234'),np.full((4,17),np.inf))]:
        with pytest.raises(ValueError):
            f.partition(np.array(chrom),y)


def test_registered_axes():
    assert list(f.CLOCKS)==['GSE69822','GSE33538','GSE53405','GSE152409','GSE282654','GSE14987']
    assert [t for block in f.CLOCKS.values() for t in block]==[
        15,40,90,180,300,30,60,120,20,40,60,120,240,1440,2880,1440,120]
