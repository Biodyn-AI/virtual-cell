import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_glioma_screens import parse_rows


def test_released_bayes_factors_become_fitness_with_all_real_rows_and_named_donors():
    headers=['Gene','G523_L','BT67_L','G549_L','Mean']
    rows=[['A','2',1,-1,30],['Not_A_Gene',0,0,0,0],['B',-3,'NA',4,-40],[None,None,None,None,None]]
    d,g,y=parse_rows(headers,rows,0,1,4,{'NOT_A_GENE'})
    assert d.tolist()==['G523','BT67','G549'] and g.tolist()==['A','B']
    np.testing.assert_equal(y,[[-2,3],[-1,np.nan],[1,-4]])
    with pytest.raises(ValueError):parse_rows(headers,[*rows,rows[0]],0,1,4,set())


def test_no_aggregation_column_can_be_mistaken_for_a_patient():
    with pytest.raises(ValueError):parse_rows(['Gene','G523','Mean'],[['A',1,2]],0,1,3,set())
