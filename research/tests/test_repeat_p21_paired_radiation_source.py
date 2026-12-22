import io
import numpy as np
from repeat_p21_paired_radiation_source import select_cells, select_hours, confirmed_fields


def test_select_only_requested_times_and_source_cells():
    csv = io.StringIO('1,2,DO_NOT_DECODE\nDO_NOT_DECODE,99,99\n3,4,NO\n')
    np.testing.assert_array_equal(select_cells(csv, [0,2], [1]), [[2],[4]])
    csv = io.StringIO('1,2\nDO_NOT_DECODE,NO\n3,4\n')
    np.testing.assert_array_equal(select_hours(csv, [0,2]), [[1,3],[2,4]])


def test_a_field_requires_a_unique_earlier_match():
    first=np.array([[1.,2.,3.],[4.,5.,6.],[6.,5.,4.]])
    second=np.array([[1.,2.,3.],[4.,5.,6.],[4.,5.,6.]])
    found=confirmed_fields(first,second,['a','b','c'])
    assert found.tolist()==['a','','']
