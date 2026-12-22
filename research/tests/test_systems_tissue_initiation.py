"""Study 791. Only artificial identifiers and leader measurements."""
import numpy as np
import pytest
from scripts import systems_tissue_initiation as ref


@pytest.mark.parametrize('text,expected',[
    ('', [np.nan]*5), ('GATT',[0,0,0,.5,.5]), ('CTTTG',[1,4,4,.8,.8]),
    ('TCT',[0,3,0,1,1]), ('C'*10+'A'*20+'T',[1,10,10,1,1/3])])
def test_leader_ends_at_annotation(text,expected):
    np.testing.assert_equal(ref.leader(text),expected)


def features():
    return dict(valid=np.array([True,False,True]),transcript=np.array(['a','','b']),
                features=np.array([[10,3,4,0],[np.nan]*4,[6,3,0,0]]))


def test_unmeasured_and_empty_are_missing():
    x = ref.leaders(features(),{'a':('a','CCTTATGTAA'),'b':('b','ATGTAA')})
    np.testing.assert_equal(x[0],[1,4,4,1,1])
    assert np.isnan(x[1:]).all()


@pytest.mark.parametrize('first',['TTCNATGTAA','CCTTATGTAGTT','CTTTATGCTA'])
def test_invalid_reference_stops(first):
    with pytest.raises(ValueError):
        ref.leaders(features(),{'a':('a',first),'b':('b','ATGTAA')})


def records():
    return [dict(hgnc_id=k,symbol=g,gene_group=f,status='Approved') for k,g,f in
            [('a','A','S ribosomal proteins|Mitochondrial ribosomal proteins'),
             ('b','B','Small subunit mitochondrial ribosomal proteins')]]


def test_exact_membership_and_independent_order():
    result = ref.members(['B','A'],['b','a'],records())
    np.testing.assert_equal(result,[[0]*5,[0,1,1,0,0]])


@pytest.mark.parametrize('wrong',['id','symbol','duplicate','withdrawn'])
def test_bad_identity_rejected(wrong):
    rows = records()
    if wrong=='duplicate':
        rows.append(rows[1])
    else:
        key = dict(id='hgnc_id',symbol='symbol',withdrawn='status')[wrong]
        rows[0][key] = 'unknown'
    with pytest.raises(ValueError):
        ref.members(['B','A'],['b','a'],rows)
