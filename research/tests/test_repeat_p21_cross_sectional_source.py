import numpy as np
from repeat_p21_cross_sectional_source import order,select_outcomes


def test_row_order_keeps_calibration_and_held_ids_disjoint_and_permutation_invariant():
    ids=[str(i) for i in range(75)];a=order('x',ids);b=order('x',ids[::-1])
    assert [ids[i] for i in a]==[ids[::-1][i] for i in b];assert not set(a[:32])&set(a[32:])


def test_selective_p21_reader_cannot_convert_other_ids():
    rows=[{'id':'one','y':'-3.'},{'id':'two','y':'DO NOT READ'}]
    np.testing.assert_array_equal(select_outcomes(rows,['one'],'id','y'),[-3.])
