"""Assay separation and nominal comparisons for the complete 722 field."""
import numpy as np
import pytest

from scripts import systems_rna_filter_score as sc
from vhcell.systems_field import build_field


@pytest.mark.parametrize('kind',['rna','protein'])
def test_roster_and_groups(kind):
    extra = sc.appended(kind)
    n = 206 if kind=='rna' else 213
    labels = ['zero','701.historical']+['prior'+str(i) for i in range(n-2)]+extra
    names,spec = build_field(labels)
    groups = sc.competitors(labels,spec,kind)
    assert len(labels)==(268 if kind=='rna' else 337)
    assert len(names)==(107602 if kind=='rna' else 170185)
    for model,collection in groups.items():
        assert len(collection['field'])==(106800 if kind=='rna' else 169176)
        assert len(collection['historical'])==n+3*n*(n-1)//2
        assert model.endswith('_translated')==(kind=='protein')
        assert names.index('701.historical') in collection['controls']
        assert names.index('719.wide_direct') in collection['controls']
        assert names.index('719.strict_filter') not in collection['controls']
        assert names.index('721.wide_boost') in collection['controls']
        assert names.index('717.concord_strict_no_exons') not in collection['controls']
        assert names.index('719.wide_filter') not in collection['controls']
        assert len(collection['own_pairs'])==3*(len(labels)-1)


def test_packet_failure_cases():
    genes = np.array(['A','B'])
    clock = np.array([0,5])
    labels = sc.METHODS[719]
    z = np.zeros((len(labels),2,2))
    fields = dict(genes=genes,minutes=clock,names=np.array(labels),rna=z)
    sc.check(719,fields,genes,clock)
    with pytest.raises(AssertionError):
        sc.check(719,fields,genes[::-1],clock)
    with pytest.raises(AssertionError):
        sc.check(719,dict(fields,names=fields['names'][::-1]),genes,clock)
    for bad in (np.nan,.5):
        z[0,0,0] = bad
        with pytest.raises(ValueError):
            sc.check(719,fields,genes,clock)


def test_aggregate_chromosome_subsets():
    roster=['1','3','7','X']
    small = ['1','7']
    values = np.arange(10.).reshape(2,5)
    counts = np.array([6,3])
    x,n = sc.align(roster,small,values,counts)
    np.testing.assert_equal(x[[0,2]],values)
    np.testing.assert_equal(x[[1,3]],0)
    np.testing.assert_equal(n,[6,0,3,0])
    with pytest.raises(ValueError):
        sc.align(['1'],small,values,counts)
