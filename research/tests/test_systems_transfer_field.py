import numpy as np
import pytest

from scripts.systems_transfer_field import assert_split, combine, duplicates


def test_repeated_group_is_always_held_together():
    design = {'A':{'lab':'x'},'B':{'lab':'x'},'C':{'lab':'y'}}
    receipt = {'sources':['C'],'held':['B','A'],'receiver':'x','outputs':{'B':'v','A':'r'}}
    assert_split(receipt,'x',design)
    for wrong in [{'sources':['A','C']},{'held':['A']},{'outputs':{'B':'v'}},{'receiver':'y'}]:
        with pytest.raises(ValueError):
            assert_split({**receipt,**wrong},'x',design)


def test_alignment_rejects_mismatched_clocks_genes_and_overlaps():
    panel = dict(genes=np.array(['a','b']),minutes=np.array([1,4]),names=np.array(['m1']),
                 predictions=np.ones((1,2,2)))
    other = {**panel,'names':np.array(['m2'])}
    symbols,times,names,pred = combine([panel,other])
    assert names==['m1','m2'] and pred.shape==(2,2,2)
    assert duplicates(names,pred)==[['m1','m2']]
    assert list(symbols)==['a','b'] and list(times)==[1,4]
    for wrong in (dict(genes=['b','a']),dict(minutes=[1,3]),dict(names=['m1']),
                  dict(predictions=np.zeros((1,2,3)))):
        with pytest.raises(ValueError):
            combine([panel,{**other,**wrong}])


def test_duplicates_distinguish_tiny_real_differences():
    v = np.ones((3,4,1))
    v[1,2,0] = np.nextafter(1.,2.)
    assert duplicates(['a','b','c'],v)==[['a','c']]
