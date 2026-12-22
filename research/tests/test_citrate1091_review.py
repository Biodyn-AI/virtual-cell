from scripts import citrate1091_review as audit


def test_reconstruct_field_independently_of_original_order():
    names=['a','b','c']
    terms=['mix75(a | b)','a','c','b','mix50(a | c)','mix25(a | b)']
    assert audit.members(terms,names[:2])==[0,1,3,5]
    assert audit.members(terms,['c'])==[2]
