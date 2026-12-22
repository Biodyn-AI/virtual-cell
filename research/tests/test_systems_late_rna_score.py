"""Source masks, privileged separation and fixed comparisons for 723."""
import numpy as np
import pytest

from scripts import systems_late_rna_score as score
from vhcell.systems_field import build_field


def test_roster():
    labels = ['zero','701.example']+[str(i) for i in range(266)]+list(score.NEW)
    names,spec = build_field(labels)
    groups = score.competitors(labels,spec)[score.MODEL]
    assert len(names)==116622
    assert len(groups['field'])==115787
    assert len(groups['historical'])==107602
    assert len(groups['same_source'])==145
    assert all(score.PRIVILEGED not in name for name in names)
    assert names.index('720.late_ridge') in groups['controls']
    assert names.index('720.late_no_waters') not in groups['controls']
    assert names.index('720.late_natural') in groups['same_source']
    for group in ('field','controls','same_source'):
        assert all(score.MODEL not in names[i] for i in groups[group])
    with pytest.raises(ValueError):
        score.competitors(labels+[score.PRIVILEGED],spec)


def test_masks_exhaustive():
    genes = np.arange(12)
    covered,early = genes%3==0,genes%2==0
    fields = dict(genes=genes,chromosome=genes//3,exon=covered,waters=early)
    masks = score.partitions(fields,genes,genes//3,genes<5)
    assert len(masks)==6
    np.testing.assert_array_equal(masks['missing'],~covered)
    np.testing.assert_equal(masks['missing']|masks['present'],masks['coding'])
    np.testing.assert_equal(masks['waters_only']|masks['neither'],masks['missing'])
    assert not (masks['waters_only']&masks['neither']).any()
    assert masks['modeled'].sum()==5
    with pytest.raises(AssertionError):
        score.partitions(fields,genes[::-1],genes//3,genes<5)


def test_clock_subset():
    ids = np.array(['a','b','c'])
    clock = np.array([1440,2880])
    y = np.arange(6.).reshape(3,2)
    sub = score.at((ids,clock,y),2880)
    np.testing.assert_equal(sub[0],ids)
    np.testing.assert_equal(sub[1],[2880])
    np.testing.assert_equal(sub[2],y[:,1:])
    with pytest.raises(ValueError):
        score.at((ids,clock,y),720)


def test_privileged_individual_only():
    genes = np.arange(20)
    p = np.zeros((1,2,len(genes)))
    fields = dict(genes=genes,names=['late_waters_full'],rna=p,minutes=[0,5])
    score.read(fields,genes,[0,5],True)
    with pytest.raises(AssertionError):
        score.read(fields,genes,[0,5],False)
    p[0,0,3] = 1.
    with pytest.raises(ValueError):
        score.read(fields,genes,[0,5],True)


def test_privileged_position():
    labels = ['zero','701.example']+[str(i) for i in range(266)]+list(score.NEW)
    (names,spec),groups = score.attach(labels)
    assert names[279]==score.PRIVILEGED and spec[279]==(279,279,1.)
    for members in groups[score.MODEL].values():
        assert 279 not in members
    assert max(max(k[:2]) for k in spec[280:])==278
    assert set(groups[score.MODEL]['field'])|set(groups[score.MODEL]['own_pairs'])==set(
        range(len(names)))-{268,279}
